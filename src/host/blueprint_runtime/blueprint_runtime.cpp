// blueprint_runtime.cpp: the blueprint runtime (blueprint_runtime.h): the look, the
// textures, the drawing of each primitive and the runtime that lays a blueprint
// out and keeps its panels' data.
#include "blueprint_runtime/blueprint_runtime.h"
#ifndef __EMSCRIPTEN__
#include "blueprint_runtime/stroke_evidence.h"
#endif
#include "audio/audio_gate.h"
#include "../../caliper_codes.gen.h"
#include "blueprint_runtime/blueprint_annotations.h"
#include "blueprint_runtime/blueprint_live_host.h"
#include "blueprint_runtime/blueprint_shortcuts.h"
#include "blueprint_runtime/blueprint_transport.h"
#include "blueprint_runtime/component_kit.h"
#include "live/live_views_scene.h"   // a scene drawn into a scene panel's rectangle
#include "live/live_scene.h"         // the scene view of a panel's entities
#include "live/ui_scene_host.h"      // embedded GPU scene viewports inside ui panels
#include "blueprint_runtime/blueprint_entities.h"
#include "scene/label_layout.h"   // fit_with_ellipsis
#include "draw/draw_host.h"
#include "pages/load_frame.h"
#include "pages/loading_run.h"
#include "pages/view_loading.h"
#include "draw/key_mask.h"                 // the programs of the scene panels
#include "scene/scene.h"   // kPalette

#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui_piece/ui_piece_input.h"
#include "alive/view_header_format.h"

#include <caliper_builder/session/program_host.h>   // DrawStatusHost, ProgramStatus
#include <caliper_builder/session/values.h>
#include <caliper_builder/blueprint/colormaps.h>   // colormap_names
#include <caliper_builder/blueprint/state.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/programs/sandbox.h>
#include <caliper_builder/blueprint/layout.h>   // effective_layout
#include <caliper_builder/session/piece_library.h>   // resolve_blueprint_pin, WorkspacePieces
#include <caliper_builder/session/history.h>

#include <imgui_internal.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cctype>
#include <cstring>
#include <limits>
#include <utility>

// The live views' categorical palette (the scene core's, scene/scene.h) and
// point sizes (live_views_draw.cpp), so a blueprint panel and a live view share them.
namespace caliper_live_views {
using caliper_scene::kPalette;
float point_size_px(uint64_t n, float scale);
}  // namespace caliper_live_views

namespace caliper_host {

namespace blueprint = caliper_builder::blueprint;
using caliper_builder::PanelData;

namespace {

ImFont* font_or_current(ImFont* f) { return f ? f : ImGui::GetFont(); }

ImVec2 text_size(ImFont* f, float size, const std::string& s) {
    return font_or_current(f)->CalcTextSizeA(size, FLT_MAX, 0.0f, s.c_str());
}

// `s` cut to `w` with an ellipsis, "" when not even that fits (the live
// views' fit_text).
std::string fit_text(ImFont* f, float size, const std::string& s, float w) {
    ImFont* font = font_or_current(f);
    return caliper_host::fit_with_ellipsis(s, w, [font, size](std::string_view t) {
        return font->CalcTextSizeA(size, FLT_MAX, 0.0f, t.data(), t.data() + t.size()).x;
    });
}

void text_at(ImDrawList* dl, ImFont* f, float size, ImVec2 p, ImU32 c, const std::string& s) {
    dl->AddText(font_or_current(f), size, ImVec2(std::round(p.x), std::round(p.y)), c, s.c_str());
}

void draw_state(const PanelState& st, const ImRect& c, const BlueprintLook& L) {
    if (caliper_load::file) load_frame().error_card();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const std::string label = fit_text(L.ui, L.ui_size, st.label, c.GetWidth());
    const std::string detail = fit_text(L.mono, L.mono_size - 1.0f, st.detail, c.GetWidth());
    const ImVec2 a = text_size(L.ui, L.ui_size, label), b = text_size(L.mono, L.mono_size - 1.0f, detail);
    const float gap = detail.empty() ? 0.0f : 4.0f * L.text_scale;
    const float top = c.Min.y + std::max(0.0f, (c.GetHeight() - a.y - gap - b.y) * 0.5f);
    const float cx = (c.Min.x + c.Max.x) * 0.5f;
    text_at(dl, L.ui, L.ui_size, ImVec2(cx - a.x * 0.5f, top), L.secondary, label);
    if (!detail.empty()) text_at(dl, L.mono, L.mono_size - 1.0f, ImVec2(cx - b.x * 0.5f, top + a.y + gap), L.faint, detail);
}

// An empty state with a line of plain words under its label, in the house
// face: how to start, where the builder shows it.
void draw_hint(const std::string& label_in, const std::string& hint_in, const ImRect& c, const BlueprintLook& L) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const std::string label = fit_text(L.ui, L.ui_size, label_in, c.GetWidth());
    const std::string hint = fit_text(L.ui, L.ui_size, hint_in, c.GetWidth());
    const ImVec2 a = text_size(L.ui, L.ui_size, label), b = text_size(L.ui, L.ui_size, hint);
    const float gap = 6.0f * L.text_scale;
    const float top = c.Min.y + std::max(0.0f, (c.GetHeight() - a.y - gap - b.y) * 0.5f);
    const float cx = (c.Min.x + c.Max.x) * 0.5f;
    text_at(dl, L.ui, L.ui_size, ImVec2(cx - a.x * 0.5f, top), L.secondary, label);
    text_at(dl, L.ui, L.ui_size, ImVec2(cx - b.x * 0.5f, top + a.y + gap), L.faint, hint);
}

// The held mark in a panel's title strip, right aligned after the title: a wait dot, the step of the
// frame that the panel keeps, and the current stage. A narrow strip drops the stage's counts first,
// then the stage. Native callers can fit the full step separately when the mark has no room.
bool draw_held_title_mark(ImDrawList* dl, const ImRect& header, const std::string& title, std::optional<std::int64_t> step,
                          const caliper::LoadStage& stage, const BlueprintLook& L) {
    const float s = L.text_scale, pad = std::round(8.0f * s), dot = std::round(3.0f * s);
    const float title_w = text_size(L.ui, L.ui_size, fit_text(L.ui, L.ui_size, title, header.GetWidth() - 2.0f * pad)).x;
    const float left = header.Min.x + pad + title_w + std::round(14.0f * s), right = header.Max.x - pad;
    std::string text;
    if (step) {
        const std::string head = "Step " + std::to_string(*step);
        const std::string dot_gap = "  \xC2\xB7  ";
        for (const std::string& candidate : {head + dot_gap + stage.description(), head + dot_gap + stage.label, head}) {
            if (text_size(L.mono, L.mono_size, candidate).x + 2.0f * dot + pad <= right - left) {
                text = candidate;
                break;
            }
        }
#ifdef __EMSCRIPTEN__
        // The browser's immediate title still uses its existing clipped step fallback.
        if (text.empty()) text = head;
#endif
    } else {
        const std::string desc = stage.description();
        for (const std::string& candidate : {desc, stage.label}) {
            if (!candidate.empty() &&
                (text_size(L.mono, L.mono_size, candidate).x + 2.0f * dot + pad <= right - left || candidate == stage.label)) {
                text = candidate;
                break;
            }
        }
    }
    if (text.empty()) return false;
    const ImVec2 ts = text_size(L.mono, L.mono_size, text);
    const float x = std::max(left, right - ts.x);
    const float y = header.Min.y + (header.GetHeight() - ts.y) * 0.5f;
    dl->PushClipRect(ImVec2(left - 2.0f * dot - pad, header.Min.y), ImVec2(right, header.Max.y - 1.0f), true);
    dl->AddRectFilled(ImVec2(x - 2.0f * dot - pad, header.Min.y), ImVec2(right, header.Max.y - 1.0f), L.plate);
    dl->AddCircleFilled(ImVec2(x - dot - std::round(6.0f * s), header.Min.y + header.GetHeight() * 0.5f), dot,
                        sternbild::col::status_wait);
    text_at(dl, L.mono, L.mono_size, ImVec2(x, y), L.accent, text);
    dl->PopClipRect();
    return true;
}

bool is_panel_error_state(PanelStateKind state) {
    return state == PanelStateKind::error || state == PanelStateKind::query_error ||
           state == PanelStateKind::mismatch || state == PanelStateKind::too_large;
}

ViewLoading::PanelRunStage to_panel_run_stage(const PanelProgress& prog) {
    const auto id = prog.stage == "starting" ? caliper::LoadStageId::python :
                    prog.stage == "weights" ? caliper::LoadStageId::model :
                    prog.stage == "rendering" || prog.stage == "waiting" ? caliper::LoadStageId::frame :
                    prog.stage == "scan" ? caliper::LoadStageId::scan : caliper::LoadStageId::data;
    caliper::LoadStage stage{id, prog.label.empty() ? "Working" : prog.label};
    if (prog.total > 0) stage.units = caliper::LoadUnits{std::max(0, prog.done), prog.total};
    if (!prog.detail.empty()) stage.detail = prog.detail;
    const bool active_run = !prog.stage.empty() && prog.stage != "rendering" && prog.stage != "waiting";
    return {std::move(stage), prog.elapsed_s, active_run};
}

// Sternbild progress or error overlay inside a panel's content rectangle:
// replaces empty/placeholder content when opaque, or floats in a framed plate
// card over a translucent scrim while existing content updates.
void draw_progress_overlay(const PanelProgress& prog, const ImRect& c, const BlueprintLook& L) {
    if (!prog.active || c.GetWidth() < 16.0f || c.GetHeight() < 16.0f) return;
    if (!prog.error && (ViewLoading::project() || !prog.translucent)) {
        ViewLoading::observe(to_panel_run_stage(prog).stage, prog.translucent);
        if (ViewLoading::project()) return;
    }
    ImGui::SetCursorScreenPos(c.Min);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::BeginChild("##panel_progress", c.GetSize(), ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoInputs |
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float s = L.text_scale;
    dl->PushClipRect(c.Min, c.Max, true);
    if (prog.translucent) {
        dl->AddRectFilled(c.Min, c.Max, IM_COL32(0x14, 0x13, 0x11, 204));
    } else {
        dl->AddRectFilled(c.Min, c.Max, L.ground);
    }

    const float pad_x = std::round(16.0f * s);
    const float pad_y = std::round(12.0f * s);
    const float inner_w = std::max(40.0f, std::min(c.GetWidth() - 2.0f * pad_x, std::round(320.0f * s)));
    const std::string heading = fit_text(L.ui, L.ui_size, prog.label.empty() ? (prog.error ? "Error" : "Working") : prog.label, inner_w);
    const ImVec2 hs = text_size(L.ui, L.ui_size, heading);

    const float bar_h = std::max(4.0f, std::round(6.0f * s));
    const float bar_w = std::max(48.0f, std::min(inner_w, std::round(260.0f * s)));
    const float gap_bar = std::round(9.0f * s);

    std::string detail = prog.detail;
    if (!prog.error && detail.empty()) {
        std::string parts;
        if (prog.total > 0) parts = std::to_string(std::max(0, prog.done)) + " / " + std::to_string(prog.total);
        if (prog.elapsed_s >= 0.0) {
            const std::string dur = caliper_builder::format_elapsed_seconds(prog.elapsed_s);
            if (!dur.empty()) parts = parts.empty() ? dur : (parts + "  \xC2\xB7  " + dur);
        }
        detail = std::move(parts);
    }

    ImFont* detail_font = prog.error ? font_or_current(L.ui) : font_or_current(L.mono);
    const float detail_size = prog.error ? L.small_size : std::max(10.0f, L.mono_size - 1.0f);
    ImVec2 ds(0.0f, 0.0f);
    std::string detail_shown;
    if (!detail.empty()) {
        if (prog.error) {
            detail_shown = detail;
            ds = detail_font->CalcTextSizeA(detail_size, FLT_MAX, inner_w, detail_shown.c_str());
            ds.y = std::min(ds.y, detail_size * 4.2f);
        } else {
            detail_shown = fit_text(L.mono, detail_size, detail, inner_w);
            ds = text_size(L.mono, detail_size, detail_shown);
        }
    }
    const float gap_det = detail_shown.empty() ? 0.0f : std::round(8.0f * s);
    const float block_h = hs.y + (bar_h > 0.0f ? gap_bar + bar_h : 0.0f) + (ds.y > 0.0f ? gap_det + ds.y : 0.0f);
    const float cx = (c.Min.x + c.Max.x) * 0.5f;
    const float top = std::round(c.Min.y + std::max(pad_y, (c.GetHeight() - block_h) * 0.5f));

    if (prog.translucent) {
        const float card_w = std::min(c.GetWidth() - 12.0f * s, std::max({hs.x, bar_w, ds.x}) + 2.0f * pad_x);
        const float card_h = std::min(c.GetHeight() - 12.0f * s, block_h + 2.0f * pad_y);
        const ImVec2 ca(std::round(cx - card_w * 0.5f), std::round(top - pad_y));
        const ImVec2 cb(ca.x + std::round(card_w), ca.y + std::round(card_h));
        dl->AddRectFilled(ca, cb, L.plate);
        dl->AddRect(ca, cb, prog.error ? sternbild::col::status_error : L.rule);
    }

    float y = top;
    text_at(dl, L.ui, L.ui_size, ImVec2(std::round(cx - hs.x * 0.5f), y),
            prog.error ? sternbild::col::error_text : L.text, heading);
    y += hs.y;

    if (bar_w > 0.0f) {
        y += gap_bar;
        const ImVec2 b0(std::round(cx - bar_w * 0.5f), std::round(y));
        const ImVec2 b1(b0.x + std::round(bar_w), b0.y + bar_h);
        if (prog.error) {
            dl->AddRectFilled(b0, b1, sternbild::col::status_error);
        } else {
            dl->AddRectFilled(b0, b1, L.plate);
            if (prog.total > 0) {
                const float frac = std::clamp(static_cast<float>(prog.done) / static_cast<float>(prog.total), 0.0f, 1.0f);
                const float fill_w = std::round(bar_w * frac);
                if (fill_w > 0.0f) dl->AddRectFilled(b0, ImVec2(b0.x + fill_w, b1.y), L.accent);
            } else {
                caliper_ui::draw_activity_mark(dl, b0, b1, L.accent, s);
            }
            dl->AddRect(b0, b1, L.rule);
        }
        y += bar_h;
    }

    if (!detail_shown.empty()) {
        y += gap_det;
        if (prog.error) {
            const float dx = std::round(cx - std::min(ds.x, inner_w) * 0.5f);
            dl->AddText(detail_font, detail_size, ImVec2(dx, y), L.secondary, detail_shown.c_str(), nullptr, inner_w);
        } else {
            text_at(dl, L.mono, detail_size, ImVec2(std::round(cx - ds.x * 0.5f), y), L.faint, detail_shown);
        }
    }
    dl->PopClipRect();
    ImGui::EndChild();
    ImGui::PopStyleVar();
}

bool is_placeholder_panel(const BlueprintPanelView& view) {
    if (!view.data.state.ready()) return true;
    if (view.data.primitive == blueprint::Primitive::text && !view.data.text.has_value) {
        const std::string& t = view.data.text.text;
        return t.empty() || t == "The trace is not available." || t == "No feature is selected.";
    }
    return false;
}

PanelProgress panel_progress_from_json(const nlohmann::json& obj, double elapsed_s, bool translucent) {
    PanelProgress p;
    if (!obj.is_object()) return p;
    const std::string state = obj.value("state", std::string());
    if (state.empty() || state == "ready" || state == "idle") return p;
    p.active = true;
    p.error = (state == "error");
    p.stage = obj.value("stage", state);
    p.label = obj.value("label", p.error ? std::string("Error") : state);
    if (obj.contains("done") && obj["done"].is_number_integer()) p.done = obj["done"].get<int>();
    if (obj.contains("total") && obj["total"].is_number_integer()) p.total = obj["total"].get<int>();
    if (p.error && obj.contains("error") && obj["error"].is_string()) p.detail = obj["error"].get<std::string>();
    p.elapsed_s = elapsed_s;
    p.translucent = translucent;
    return p;
}

}  // namespace

// ---- the look ----------------------------------------------------------------------

BlueprintLook house_blueprint_look(float text_scale) {
    BlueprintLook l;
    const float s = text_scale > 0.0f ? text_scale : 1.0f;
    l.ui = sternbild::fonts().ui;
    l.mono = sternbild::fonts().mono;
    l.ui_size = sternbild::font_size::ui * s;
    l.small_size = sternbild::font_size::ui_small * s;
    l.mono_size = sternbild::font_size::ui_small * s;   // the live views' info and axes size
    l.text_scale = s;
    l.ground = sternbild::col::ground;
    l.deep = sternbild::col::deep;
    l.plate = sternbild::col::plate;
    l.plate_hover = sternbild::col::plate_hover;
    l.rule = sternbild::col::rule;
    l.rule_faint = sternbild::col::rule_faint;
    l.text = sternbild::col::parchment;
    l.secondary = sternbild::col::secondary;
    l.faint = sternbild::col::faint;
    l.accent = sternbild::col::bronze;
    l.line = sternbild::col::parchment;
    return l;
}

ImU32 blueprint_palette_color(size_t i) {
    static const ImU32 kHouse[] = {sternbild::col::vehicle, sternbild::col::dog, sternbild::col::bird,
                                   sternbild::col::cat, sternbild::col::other};
    constexpr size_t n = sizeof(kHouse) / sizeof(kHouse[0]);
    return i < n ? kHouse[i] : (ImU32)caliper_live_views::kPalette[(i - n) % 16];
}

void BlueprintColorKey::reset(const blueprint::Blueprint& s) {
    index_.clear();
    for (const auto& p : s.panels) {
        if (p.primitive != blueprint::Primitive::series) continue;
        const auto y = p.bind.find("y");
        if (y == p.bind.end()) continue;
        for (const auto& b : y->second.bindings) color(blueprint_binding_name(s, b));
    }
}

size_t BlueprintColorKey::index(const std::string& name) {
    auto it = index_.find(name);
    if (it == index_.end()) it = index_.emplace(name, index_.size()).first;
    return it->second;
}

bool BlueprintColorKey::find_index(const std::string& name, size_t* out) const {
    const auto it = index_.find(name);
    if (it == index_.end()) return false;
    if (out) *out = it->second;
    return true;
}

ImU32 BlueprintColorKey::color(const std::string& name) {
    return blueprint_palette_color(index(name));
}

bool BlueprintColorKey::find(const std::string& name, ImU32* out) const {
    size_t i = 0;
    if (!find_index(name, &i)) return false;
    *out = blueprint_palette_color(i);
    return true;
}

// ---- textures -----------------------------------------------------------------------

BlueprintTextures::~BlueprintTextures() {
    // The backend destroys what is still registered when it shuts down; a
    // context that is gone has nothing left to unregister from.
    const bool ctx = ImGui::GetCurrentContext() != nullptr;
    for (ImTextureData* t : live_) {
        if (ctx) ImGui::UnregisterUserTexture(t);
        IM_DELETE(t);
    }
    for (ImTextureData* t : dying_) {
        if (ctx) ImGui::UnregisterUserTexture(t);
        IM_DELETE(t);
    }
}

ImTextureData* BlueprintTextures::create(int w, int h, const uint8_t* rgba) {
    if (w <= 0 || h <= 0 || !rgba || !ImGui::GetCurrentContext()) return nullptr;
    ImTextureData* t = IM_NEW(ImTextureData)();
    t->Create(ImTextureFormat_RGBA32, w, h);
    std::memcpy(t->GetPixels(), rgba, (size_t)w * (size_t)h * 4);
    t->UseColors = true;
    ImGui::RegisterUserTexture(t);
    live_.push_back(t);
    return t;
}

void BlueprintTextures::release(ImTextureData* tex) {
    if (!tex) return;
    const auto it = std::find(live_.begin(), live_.end(), tex);
    if (it == live_.end()) return;
    live_.erase(it);
    tex->WantDestroyNextFrame = true;
    dying_.push_back(tex);
}

void BlueprintTextures::collect() {
    for (size_t i = 0; i < dying_.size();) {
        ImTextureData* t = dying_[i];
        // Destroyed by the backend, or never seen by one.
        const bool gone = t->Status == ImTextureStatus_Destroyed ||
                          (t->TexID == ImTextureID_Invalid && t->Status != ImTextureStatus_OK);
        if (gone && ImGui::GetCurrentContext()) {
            ImGui::UnregisterUserTexture(t);
            IM_DELETE(t);
            dying_.erase(dying_.begin() + (ptrdiff_t)i);
        } else {
            ++i;
        }
    }
}

// ---- sources ----------------------------------------------------------------------------

// ---- one panel --------------------------------------------------------------------------

float blueprint_panel_strip_height(const BlueprintLook& L, bool show_title, float panel_height) {
    return show_title ? std::min(panel_height, std::round(L.ui_size + 9.0f * L.text_scale)) : 0.0f;
}

namespace {

// The mark of a panel drawn from a preview: "PREVIEW" in the small UI face,
// uppercase and tracked like the house's labels, in bronze. Returns its width.
float preview_tag_width(const BlueprintLook& L) {
    return sternbild::text_tracked_width(L.ui, L.small_size, "PREVIEW", std::round(L.small_size * 0.08f));
}

void preview_tag(ImDrawList* dl, const BlueprintLook& L, ImVec2 pos) {
    sternbild::text_tracked(dl, L.ui, L.small_size, pos, L.accent, "PREVIEW", std::round(L.small_size * 0.08f));
}

std::string current_program_workspace();

caliper_ui::UiLookColors to_ui_look(const BlueprintLook& L) {
    caliper_ui::UiLookColors out = caliper_ui::sternbild_ui_look();
    if (L.ui) out.ui_font = L.ui;
    if (L.mono) out.mono_font = L.mono;
    out.ui_size = L.ui_size;
    out.small_size = L.small_size;
    out.mono_size = L.mono_size;
    out.text_scale = L.text_scale;
    out.ground = L.ground;
    out.deep = L.deep;
    out.plate = L.plate;
    out.plate_hover = L.plate_hover;
    out.rule = L.rule;
    out.rule_faint = L.rule_faint;
    out.text = L.text;
    out.secondary = L.secondary;
    out.faint = L.faint;
    out.accent = L.accent;
    out.line = L.line;
    out.flat_point = L.flat_point;
    return out;
}

constexpr std::size_t kForeignSourcePreviewMaxBytes = 16384;

std::string build_piece_source_preview(const blueprint::Piece& piece) {
    std::string out;
    const std::string manifest = blueprint::piece_to_toml(piece);
    if (!manifest.empty()) {
        out += "-- piece.toml --\n";
        out += manifest;
        if (out.back() != '\n') out += '\n';
    }
    static constexpr const char* kPreviewFiles[] = {"common.wgsl", "derive.wgsl", "draw.wgsl", "ui.luau"};
    for (const char* fname : kPreviewFiles) {
        const auto it = piece.files.find(fname);
        if (it == piece.files.end() || it->second.empty()) continue;
        if (!out.empty()) out += '\n';
        out += "-- ";
        out += fname;
        out += " --\n";
        out += it->second;
        if (out.back() != '\n') out += '\n';
    }
    if (out.size() > kForeignSourcePreviewMaxBytes) {
        std::size_t cut = kForeignSourcePreviewMaxBytes;
        while (cut > 0 && (static_cast<unsigned char>(out[cut]) & 0xC0u) == 0x80u) --cut;
        out.resize(cut);
        out += "\n... (truncated)\n";
    }
    return out;
}

caliper_ui::UiForeignReviewInfo build_foreign_review_info(const blueprint::Blueprint& shown,
                                                          const blueprint::Program& prog,
                                                          const blueprint::Piece& piece,
                                                          const std::string& hash,
                                                          bool is_ui) {
    caliper_ui::UiForeignReviewInfo info;
    info.program_id = prog.id;
    if (prog.piece) {
        info.piece_pin = prog.piece->name + "@" + std::to_string(prog.piece->version);
        info.piece_from = blueprint::piece_from_name(prog.piece->from);
    } else {
        info.piece_pin = piece.name + "@" + std::to_string(piece.version);
        info.piece_from = "inline";
    }
    info.piece_hash = hash;
    info.origin = shown.provenance.from.value_or("foreign blueprint");
    if (is_ui) {
        info.frame_ms = piece.ui ? piece.ui->frame_ms.value_or(blueprint::piece_limits::kFrameMsDefault)
                                 : blueprint::piece_limits::kFrameMsDefault;
        char buf[160];
        std::snprintf(buf, sizeof buf, "frame_ms <= %.1f ms, memory <= %zu MiB", info.frame_ms,
                      caliper_ui::limits::kMemoryBytesMax >> 20);
        info.limits_summary = buf;
    } else {
        info.frame_ms = piece.draw ? piece.draw->frame_ms.value_or(0.0) : 0.0;   // 0: the piece states none
        const std::uint32_t mem_mb = piece.draw
                                         ? piece.draw->memory_mb.value_or(blueprint::piece_limits::kDrawMemoryMbDefault)
                                         : blueprint::piece_limits::kDrawMemoryMbDefault;
        char buf[160];
        if (info.frame_ms > 0)
            std::snprintf(buf, sizeof buf, "frame_ms <= %.1f ms, memory <= %u MiB", info.frame_ms,
                          static_cast<unsigned>(mem_mb));
        else
            std::snprintf(buf, sizeof buf, "memory <= %u MiB", static_cast<unsigned>(mem_mb));
        info.limits_summary = buf;
    }
    info.source_preview = build_piece_source_preview(piece);
    info.allow_approve = false;
    return info;
}

struct ResourceFieldShape {
    std::uint32_t components = 0;
    char kind = 'f';   // 'f' f32, 'i' i32, 'u' u32
};

ResourceFieldShape resource_field_shape(const std::string& type) {
    if (type == "f32") return {1, 'f'};
    if (type == "i32") return {1, 'i'};
    if (type == "u32") return {1, 'u'};
    if (type == "vec2<f32>") return {2, 'f'};
    if (type == "vec4<f32>") return {4, 'f'};
    if (type == "vec2<u32>") return {2, 'u'};
    if (type == "vec4<u32>") return {4, 'u'};
    return {};
}

void read_resource_scalar(const std::uint8_t* p, char kind, nlohmann::json& out) {
    if (kind == 'f') {
        float f = 0.0f;
        std::memcpy(&f, p, 4);
        out.push_back(static_cast<double>(f));
    } else if (kind == 'i') {
        std::int32_t i = 0;
        std::memcpy(&i, p, 4);
        out.push_back(i);
    } else {
        std::uint32_t u = 0;
        std::memcpy(&u, p, 4);
        out.push_back(u);
    }
}

caliper_draw::DrawHost::ResourceHistory draw_resource_history(caliper_builder::StepHistorySource* history) {
    if (!history) return {};
    return [history](const std::string& program, const std::string& resource) {
        std::vector<caliper_draw::ResourceVersion> out;
        for (const auto& v : history->resource_versions(program + "/" + resource)) {
            if (!v.bytes) continue;
            caliper_draw::ResourceVersion r;
            r.resource = resource;
            r.step = v.step;
            r.serial = v.serial;
            r.count = v.count;
            r.width = v.width;
            r.height = v.height;
            r.format = v.format;
            r.elements = v.elements;
            r.owner = v.bytes;
            r.bytes = v.bytes->data();
            r.size = v.bytes->size();
            out.push_back(std::move(r));
        }
        return out;
    };
}

caliper_ui::UiResourceData decode_ui_resource(const caliper_builder::KeptResource& kr,
                                              const caliper_builder::ResourceVersion& rv) {
    caliper_ui::UiResourceData rd;
    rd.step = rv.step;
    rd.count = rv.count;
    rd.stride = rv.stride;
    rd.width = rv.width;
    rd.height = rv.height;
    rd.fields.reserve(kr.fields.size());
    rd.field_components.reserve(kr.fields.size());
    for (const caliper_builder::ResourceField& rf : kr.fields) {
        rd.fields.push_back(rf.name);
        const ResourceFieldShape shape = resource_field_shape(rf.type);
        const std::uint64_t end = std::uint64_t(rf.offset) + std::uint64_t(shape.components) * 4;
        rd.field_components.push_back(end <= rv.stride ? shape.components : 0);
    }

    rd.values = nlohmann::json::array();
    if (!rv.bytes || rv.stride == 0) return rd;
    const std::vector<std::uint8_t>& bytes = *rv.bytes;
    const std::uint64_t stride = rv.stride;
    const std::uint64_t valid = rv.count;
    const std::uint64_t take = valid <= caliper_ui::limits::kResourceElementsMax ? valid : 0;
    rd.truncated = valid > caliper_ui::limits::kResourceElementsMax;
    const bool scalar_f32 = kr.fields.empty() && stride == 4;
    for (std::uint64_t i = 0; i < take; ++i) {
        const std::uint64_t at = i * stride;
        if (at + stride > bytes.size()) break;
        if (scalar_f32) {
            float f = 0.0f;
            std::memcpy(&f, bytes.data() + at, 4);
            rd.values.push_back(static_cast<double>(f));
        } else {
            nlohmann::json elem = nlohmann::json::array();
            if (kr.fields.empty()) {
                for (std::uint32_t w = 0; w + 4 <= stride; w += 4)
                    read_resource_scalar(bytes.data() + at + w, 'f', elem);
            } else {
                for (std::size_t field = 0; field < kr.fields.size(); ++field) {
                    const caliper_builder::ResourceField& rf = kr.fields[field];
                    const ResourceFieldShape shape = resource_field_shape(rf.type);
                    for (std::uint32_t c = 0; c < rd.field_components[field]; ++c)
                        read_resource_scalar(bytes.data() + at + rf.offset + 4 * c, shape.kind, elem);
                }
            }
            rd.values.push_back(std::move(elem));
        }
    }
    return rd;
}

caliper_builder::PickFields pick_fields_from_ui_write(const std::string& panel_id, const nlohmann::json& f) {
    caliper_builder::PickFields out;
    out.entity = panel_id;
    if (!f.is_object()) return out;
    auto opt_int = [&](const char* k) -> std::optional<std::int64_t> {
        const auto it = f.find(k);
        if (it == f.end() || !it->is_number()) return std::nullopt;
        const double d = it->get<double>();
        if (!std::isfinite(d) || std::fabs(d) > 9007199254740991.0) return std::nullopt;
        return static_cast<std::int64_t>(std::llround(d));
    };
    auto opt_num = [&](const char* k) -> std::optional<double> {
        const auto it = f.find(k);
        if (it == f.end() || !it->is_number()) return std::nullopt;
        const double d = it->get<double>();
        if (!std::isfinite(d)) return std::nullopt;
        return d;
    };
    if (const auto it = f.find("entity"); it != f.end() && it->is_string()) out.entity = it->get<std::string>();
    out.index = opt_int("index");
    out.row_id = opt_int("row_id");
    out.row = opt_int("row");
    out.column = opt_int("column");
    out.step = opt_int("step");
    out.value = opt_num("value");
    const auto x = opt_num("x");
    const auto y = opt_num("y");
    const auto z = opt_num("z");
    if (x || y || z) out.position = std::array<double, 3>{x.value_or(0.0), y.value_or(0.0), z.value_or(0.0)};
    if (const auto it = f.find("annotation"); it != f.end() && it->is_string())
        out.annotation = it->get<std::string>();
    if (const auto it = f.find("fields"); it != f.end() && it->is_object() && !it->empty()) {
        for (auto fit = it->begin(); fit != it->end() && out.program_fields.size() < 32; ++fit) {
            if (fit.value().is_number() && std::isfinite(fit.value().get<double>()))
                out.program_fields.emplace_back(fit.key(), fit.value().get<double>());
        }
        if (!out.program_fields.empty()) out.program = out.entity.empty() ? panel_id : out.entity;
    }
    return out;
}

struct ResolvedUiProgram {
    bool has_program = false;
    std::string program_id;
    std::string piece_hash;
    std::string piece_hash_hex;
    std::string source;
    std::optional<double> declared_frame_ms;
    std::vector<blueprint::PieceParam> piece_params;
    caliper_ui::UiDiagnostic refusal;
    std::optional<caliper_ui::UiForeignReviewInfo> foreign_review;
};

const blueprint::Program* find_ui_program(const blueprint::Blueprint& shown, const std::string& panel_id,
                                          const caliper_builder::WorkspacePieces& pieces) {
    const blueprint::Program* fallback = nullptr;
    for (const blueprint::Program& p : shown.programs) {
        if (!p.piece || p.panel.value_or("") != panel_id) continue;
        if (!fallback) fallback = &p;
        const caliper_builder::FoundPiece f = caliper_builder::find_piece(
            caliper_builder::PieceLibrary::builtin(), pieces, shown,
            p.piece->from, p.piece->name, p.piece->version);
        if (!f.error && f.piece.ui.has_value())
            return &p;
    }
    return fallback;
}

ResolvedUiProgram resolve_ui_program(const blueprint::Blueprint& shown, const blueprint::Program& prog,
                                     const caliper_builder::WorkspacePieces& pieces) {
    namespace pg = caliper_builder::programs;
    ResolvedUiProgram out;
    out.has_program = true;
    out.program_id = prog.id;
    if (!prog.piece) {
        out.refusal.code = pg::kPieceMissing;
        out.refusal.message = "The program " + prog.id + " pins no piece.";
        return out;
    }
    const blueprint::PieceRef& ref = *prog.piece;
    const std::string pin = ref.name + "@" + std::to_string(ref.version);
    if (ref.hash.empty()) {
        out.refusal.code = caliper_codes::kBlueprintMissingKey;
        out.refusal.message = caliper_builder::pin_without_hash_message(ref);
        return out;
    }
    const caliper_builder::FoundPiece f =
        caliper_builder::resolve_blueprint_pin(caliper_builder::PieceLibrary::builtin(), pieces, shown, ref);
    if (f.error) {
        out.refusal.code = f.error.code;
        out.refusal.message = f.error.message;
        return out;
    }
    const std::string hash = pg::piece_hash(f.piece);
    if (hash != ref.hash) {
        out.refusal.code = pg::kPieceHashMismatch;
        out.refusal.message = "The piece " + pin + " has the hash " + hash + ", and the program " + prog.id +
                              " pins " + ref.hash + ".";
        return out;
    }
    if (shown.provenance.foreign) {
        const std::string hex = hash.compare(0, 7, "sha256:") == 0 ? hash.substr(7) : hash;
        const pg::Verdict v = pg::check_provenance(shown.provenance, blueprint::program_target(prog), hex);
        if (!v.ok()) {
            out.piece_hash = hash;
            out.piece_hash_hex = hex;
            out.refusal.code = caliper_codes::kProgramNeedsReview;
            out.refusal.message = v.message;
            out.foreign_review = build_foreign_review_info(shown, prog, f.piece, hash, /*is_ui=*/true);
            return out;
        }
    }
    if (!f.piece.ui) {
        out.refusal.code = pg::kPieceBadManifest;
        out.refusal.message = "The piece " + pin + " has no UI script.";
        return out;
    }
    const auto ui_it = f.piece.files.find("ui.luau");
    if (ui_it == f.piece.files.end() || ui_it->second.empty()) {
        out.refusal.code = pg::kPieceBadManifest;
        out.refusal.message = "The piece " + pin + " has no ui.luau file.";
        return out;
    }
    out.piece_hash = hash;
    out.piece_hash_hex = hash.compare(0, 7, "sha256:") == 0 ? hash.substr(7) : hash;
    out.source = ui_it->second;
    out.declared_frame_ms = f.piece.ui->frame_ms;
    out.piece_params = f.piece.params;
    return out;
}

nlohmann::json read_ui_ref(const blueprint::Reference& r, const caliper_builder::ValueStore* values,
                           const caliper_builder::StepHistorySource* history) {
    if (r.kind == blueprint::Reference::Kind::state && r.target == blueprint::kCursorState && history) {
        const caliper_builder::CursorState cur = history->cursor();
        const std::string f = r.field.value_or("step");
        if (f == "first") return cur.first;
        if (f == "latest") return cur.latest;
        if (f == "step") return cur.step;
    }
    return values ? values->value(r) : r.fallback;
}

caliper_draw::DrawHost::Evaluate draw_param_values(const caliper_builder::ValueStore* values,
                                                 const caliper_builder::StepHistorySource* history) {
    if (!values) return {};
#ifdef __EMSCRIPTEN__
    return [values, history](const blueprint::Reference& ref) -> nlohmann::json {
        if (history && ref.kind == blueprint::Reference::Kind::state && ref.target == blueprint::kCursorState) {
            // Cursor bindings select the same frame as caliper_view and the resources.
            if (!ref.field || *ref.field == "step") return history->frame_cursor().step;
            if (*ref.field == "live") return history->frame_cursor().live;
        }
        return values->value(ref);
    };
#else
    (void)history;
    return [values](const blueprint::Reference& ref) { return values->value(ref); };
#endif
}

caliper_ui::UiRawDType map_builder_dtype(caliper_builder::DType dt) {
    using D = caliper_builder::DType;
    using R = caliper_ui::UiRawDType;
    switch (dt) {
        case D::f16: return R::f16;
        case D::f32: return R::f32;
        case D::f64: return R::f64;
        case D::i8: return R::i8;
        case D::u8: return R::u8;
        case D::i16: return R::i16;
        case D::u16: return R::u16;
        case D::i32: return R::i32;
        case D::u32: return R::u32;
        case D::i64: return R::i64;
        case D::u64: return R::u64;
        case D::boolean: return R::boolean;
    }
    return R::f32;
}

bool raw_source_from_kept_resource(
    const caliper_builder::KeptResource& kr,
    const caliper_builder::ResourceVersion& rv,
    caliper_ui::UiRawSource* out) {
    if (!out || !rv.bytes || rv.bytes->empty())
        return false;
    *out = caliper_ui::UiRawSource{};
    out->source_id = kr.key;
    out->serial = rv.serial;
    out->step = rv.step;
    out->data = rv.bytes->data();
    out->byte_len = rv.bytes->size();
    out->owner = rv.bytes;
    if (rv.width > 0 && rv.height > 0) {
        if (rv.format == "r32float" || rv.format == "f32") {
            out->dtype = caliper_ui::UiRawDType::f32;
            out->shape = {static_cast<std::int64_t>(rv.height), static_cast<std::int64_t>(rv.width)};
        } else {
            out->dtype = caliper_ui::UiRawDType::u8;
            out->shape = {static_cast<std::int64_t>(rv.height), static_cast<std::int64_t>(rv.width), 4};
        }
        return true;
    }
    if (rv.stride == 0 || rv.count == 0)
        return false;
    out->row_stride = rv.stride;
    if (!kr.fields.empty()) {
        for (const caliper_builder::ResourceField& rf : kr.fields) {
            const ResourceFieldShape sh = resource_field_shape(rf.type);
            if (sh.components == 0)
                continue;
            const caliper_ui::UiRawDType cdt =
                sh.kind == 'i' ? caliper_ui::UiRawDType::i32
                : sh.kind == 'u' ? caliper_ui::UiRawDType::u32
                                 : caliper_ui::UiRawDType::f32;
            static constexpr const char* kSuffix[4] = {".x", ".y", ".z", ".w"};
            for (std::uint32_t c = 0; c < sh.components; ++c) {
                const std::uint32_t off = rf.offset + 4u * c;
                if (off + 4u > rv.stride)
                    break;
                out->column_names.push_back(sh.components == 1 ? rf.name : (rf.name + kSuffix[c]));
                out->field_offsets.push_back(off);
                out->field_dtypes.push_back(cdt);
            }
        }
        if (!out->column_names.empty()) {
            out->dtype = out->field_dtypes[0];
            out->shape = {
                static_cast<std::int64_t>(rv.count),
                static_cast<std::int64_t>(out->column_names.size()),
            };
            return true;
        }
    }
    const std::size_t cols = std::max<std::size_t>(1, rv.stride / 4u);
    out->dtype = caliper_ui::UiRawDType::f32;
    out->row_stride = (rv.stride == cols * 4u) ? 0u : rv.stride;
    out->shape = {static_cast<std::int64_t>(rv.count), static_cast<std::int64_t>(cols)};
    return true;
}

nlohmann::json ui_states_snapshot(const blueprint::Blueprint& shown, const caliper_builder::ValueStore* values) {
    auto states = nlohmann::json::object();
    for (const blueprint::StateVar& sv : shown.states) {
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = sv.id;
        nlohmann::json v = values ? values->value(ref) : nlohmann::json();
        if (v.is_null()) v = blueprint::state_initial_value(sv);
        states[sv.id] = std::move(v);
    }
    return states;
}

bool audio_clip_meta_from_tensor(const caliper_builder::TensorData& t, caliper_ui::UiAudioClipMeta* out) {
    if (!out || !t.valid()) return false;
    const std::uint32_t sr = t.sample_rate_hz();
    if (sr < caliper_audio::kMinSampleRateHz || sr > caliper_audio::kMaxSampleRateHz) return false;
    if (t.dtype() != caliper_builder::DType::f32 || t.rank() != 2) return false;
    if (t.shape()[0] < 1 || (t.shape()[1] != 1 && t.shape()[1] != 2)) return false;
    out->sample_rate = sr;
    out->channels = static_cast<std::uint32_t>(t.shape()[1]);
    out->frames = static_cast<std::uint64_t>(t.shape()[0]);
    out->duration_s = static_cast<double>(out->frames) / static_cast<double>(sr);
    return true;
}

std::shared_ptr<const caliper_audio::AudioClipData> audio_clip_data_from_tensor(const caliper_builder::TensorData& t) {
    caliper_ui::UiAudioClipMeta meta;
    if (!audio_clip_meta_from_tensor(t, &meta) || t.data() == nullptr) return nullptr;
    if (meta.frames > (std::numeric_limits<std::size_t>::max() / meta.channels)) return nullptr;
    const std::size_t sample_count = static_cast<std::size_t>(meta.frames) * static_cast<std::size_t>(meta.channels);
    const std::uint64_t need_bytes = static_cast<std::uint64_t>(sample_count) * sizeof(float);
    if (t.nbytes() < need_bytes) return nullptr;

    auto clip = std::make_shared<caliper_audio::AudioClipData>();
    clip->frames = meta.frames;
    clip->channels = meta.channels;
    clip->sample_rate = meta.sample_rate;
    const auto addr = reinterpret_cast<std::uintptr_t>(t.data());
    if (t.storage_owner() != nullptr && (addr % alignof(float)) == 0) {
        clip->storage_owner = t.storage_owner();
        clip->external_samples = reinterpret_cast<const float*>(t.data());
    } else {
        clip->samples.resize(sample_count);
        std::memcpy(clip->samples.data(), t.data(), static_cast<std::size_t>(need_bytes));
    }
    return clip;
}

caliper_ui::UiFrameInput build_ui_frame_input(
    const blueprint::Blueprint& shown, const std::string& panel_id,
    const blueprint::Program& prog, const ResolvedUiProgram& resolved,
    const ImRect& content, std::uint64_t frame, bool viewer_only,
    const caliper_builder::ValueStore* values,
    const caliper_builder::StepHistorySource* history,
    const PreparedUi& ui_data,
    const nlohmann::json* hovered = nullptr,
    const std::map<std::string, caliper_ui::UiKeySpaceSnapshot>* key_spaces = nullptr,
    std::uint64_t picks_global_version = 0,
    std::uint64_t picks_next_seq = 0,
    const std::map<std::string, std::string>* panel_selection_spaces = nullptr,
    const std::map<std::string, caliper_ui::UiPickData>* prior_implicit_hovers = nullptr) {
    caliper_ui::UiFrameInput input;
    input.panel_id = panel_id;
    input.width = content.GetWidth();
    input.height = content.GetHeight();
    const float dt = ImGui::GetIO().DeltaTime;
    input.dt = (dt > 0.0f && std::isfinite(dt)) ? dt : (1.0f / 60.0f);
    input.frame = frame;
    input.viewer_only = viewer_only;
    if (history) {
        const caliper_builder::CursorState cur = history->cursor();
        const std::vector<std::int64_t> kept = history->kept_steps();
        input.cursor.has_history = !kept.empty();
        input.cursor.step = (cur.live && input.cursor.has_history) ? cur.latest : cur.step;
        input.cursor.first = cur.first;
        input.cursor.latest = cur.latest;
        input.cursor.live = cur.live;
        input.cursor.playing = cur.playing;
        input.cursor.speed = cur.speed;
        if (kept.size() > caliper_ui::limits::kResourceElementsMax) {
            const std::size_t start = kept.size() - caliper_ui::limits::kResourceElementsMax;
            input.cursor.steps.assign(kept.begin() + static_cast<std::ptrdiff_t>(start), kept.end());
        } else {
            input.cursor.steps = kept;
        }
        if (!kept.empty() || cur.latest > 0 || cur.step > 0)
            input.step = cur.live ? cur.latest : cur.step;
        const std::int64_t rstep = cur.live ? std::numeric_limits<std::int64_t>::max() : cur.step;
        const std::string own_prefix = prog.id + "/";
        for (const caliper_builder::KeptResource& kr : history->kept_resources()) {
            const std::optional<caliper_builder::ResourceVersion> rv = history->resource_at(kr.key, rstep);
            if (!rv || !rv->bytes) continue;
            input.source_revision ^= rv->serial + 0x9e3779b97f4a7c15ull + (input.source_revision << 6) + (input.source_revision >> 2);
            caliper_ui::UiResourceData rd = decode_ui_resource(kr, *rv);
            if (kr.key.size() > own_prefix.size() && kr.key.compare(0, own_prefix.size(), own_prefix) == 0) {
                input.resources[kr.key.substr(own_prefix.size())] = rd;
            }
            const std::string prog_binding = "program:" + kr.key;
            for (const auto& [slot_name, target] : prog.bind) {
                if (target == prog_binding) input.resources[slot_name] = rd;
            }
            input.resources[kr.key] = std::move(rd);
        }
    }
    input.states = ui_states_snapshot(shown, values);
    for (const blueprint::PieceParam& pp : resolved.piece_params) input.params[pp.name] = pp.default_value;
    for (const auto& [name, place] : prog.params) {
        double v = 0.0;
        if (!blueprint::is_reference(place)) {
            v = std::get<double>(place);
        } else {
            const blueprint::Reference& r = std::get<blueprint::Reference>(place);
            const nlohmann::json now = read_ui_ref(r, values, history);
            if (now.is_number() && std::isfinite(now.get<double>())) v = now.get<double>();
            else if (r.fallback.is_number()) v = r.fallback.get<double>();
        }
        input.params[name] = v;
    }
    input.bound_sources = ui_data.bound_sources;
    // Fixed panel sources also supply readiness through their prepared slots.
    if (input.bound_sources.empty()) {
        if (const auto* panel = shown.find_panel(panel_id)) {
            for (const auto& [slot, binding] : panel->bind) {
                if (binding.bindings.empty()) continue;
                const auto it = ui_data.raw_sources.find(slot);
                const bool on_demand = caliper::is_on_demand_catalog(
                    blueprint_source_origin(shown, blueprint_root_source_id(shown, binding.bindings.front())));
                const std::string& bound = binding.bindings.front();
                const auto* source = shown.find_source(bound.substr(0, bound.find('.')));
                const bool no_history = source && caliper_builder::keeps_no_history(shown, *source);
                input.bound_sources.push_back({bound, slot,
                    it == ui_data.raw_sources.end() ? caliper::SourceState::unavailable : caliper::SourceState::ready,
                    it == ui_data.raw_sources.end() ? std::nullopt : it->second.step, on_demand, no_history});
            }
        }
    }
    for (const auto& [slot, binding] : prog.bind) {
        if (binding.rfind("program:", 0) != 0) continue;
        const auto it = input.resources.find(slot);
        input.bound_sources.push_back({binding, slot,
            it == input.resources.end() ? caliper::SourceState::unavailable : caliper::SourceState::ready,
            it == input.resources.end() ? std::nullopt : std::optional<std::int64_t>(it->second.step)});
    }
    std::optional<std::int64_t> held_step;
#ifdef __EMSCRIPTEN__
    // A newer evaluation reply stays ready at a held cursor but supplies no draw step.
    if (!input.cursor.live) {
        held_step = input.cursor.step;
        input.step = held_step;
    }
#endif
    if (const auto gate = caliper::source_gate(input.bound_sources, held_step); gate.step) input.step = gate.step;
    for (const auto& [slot, raw] : ui_data.raw_sources)
        input.source_revision ^= raw.serial + 0x9e3779b97f4a7c15ull + (input.source_revision << 6) + (input.source_revision >> 2);
    input.series = ui_data.series;
    input.tensors = ui_data.tensors;
    input.tables = ui_data.tables;

    for (const auto& kv : ui_data.raw_sources) {
        const std::string& slot = kv.first;
        const PreparedUiRawSource& rs = kv.second;
        input.slot_to_source[slot] = blueprint_root_source_id(shown, rs.source_id.empty() ? slot : rs.source_id);
    }
    if (const blueprint::Panel* bp_panel = shown.find_panel(panel_id)) {
        for (const auto& kv : bp_panel->bind) {
            if (!kv.second.bindings.empty()) {
                input.slot_to_source.emplace(
                    kv.first, blueprint_root_source_id(shown, kv.second.bindings.front()));
            }
        }
    }
    for (const auto& kv : prog.bind) {
        if (kv.second.rfind("program:", 0) == 0) {
            input.slot_to_source.emplace(kv.first, kv.second.substr(8));
        } else {
            input.slot_to_source.emplace(kv.first, blueprint_root_source_id(shown, kv.second));
        }
    }
    for (const blueprint::Source& src : shown.sources) {
        if (src.from && !src.from->empty()) {
            input.slot_to_source.emplace(src.id, blueprint_root_source_id(shown, src.id));
        }
    }

    const std::int64_t active_step = input.step.value_or(0);
    const std::int64_t rstep =
        (history && !history->cursor().live) ? history->cursor().step : std::numeric_limits<std::int64_t>::max();
    input.source_resolver =
        [&shown, &ui_data, &prog, history, active_step, rstep](
            std::string_view slot_name,
            caliper_ui::UiRawSource* out) -> bool {
        if (!out)
            return false;
        const std::string key(slot_name);
        if (const auto it = ui_data.raw_sources.find(key); it != ui_data.raw_sources.end()) {
            const PreparedUiRawSource& rs = it->second;
            *out = caliper_ui::UiRawSource{};
            out->source_id = blueprint_root_source_id(shown, rs.source_id.empty() ? key : rs.source_id);
            out->serial = rs.serial;
            out->step = rs.step.value_or(active_step);
            if (rs.tensor.valid()) {
                out->dtype = map_builder_dtype(rs.tensor.dtype());
                out->shape = rs.tensor.shape();
                out->data = rs.tensor.data();
                out->byte_len = rs.tensor.nbytes();
                out->owner = rs.tensor.storage_owner();
                return true;
            }
            if (rs.table_rows.is_array()) {
                out->column_names = rs.column_names;
                auto rows = std::make_shared<nlohmann::json>(rs.table_rows);
                out->table_rows = rows.get();
                out->owner = std::move(rows);
                return true;
            }
        }
        if (history) {
            const std::string own_prefix = prog.id + "/";
            std::string bound_key;
            if (const auto bit = prog.bind.find(key); bit != prog.bind.end()) {
                if (bit->second.rfind("program:", 0) == 0)
                    bound_key = bit->second.substr(8);
            }
            for (const caliper_builder::KeptResource& kr : history->kept_resources()) {
                const bool match =
                    (!bound_key.empty() && kr.key == bound_key) ||
                    kr.key == key ||
                    (kr.key.size() > own_prefix.size() &&
                     kr.key.compare(0, own_prefix.size(), own_prefix) == 0 &&
                     kr.key.compare(own_prefix.size(), std::string::npos, key) == 0);
                if (!match)
                    continue;
                const std::optional<caliper_builder::ResourceVersion> rv = history->resource_at(kr.key, rstep);
                if (!rv)
                    continue;
                if (raw_source_from_kept_resource(kr, *rv, out))
                    return true;
            }
        }
        return false;
    };
    input.selections = nlohmann::json::object();
    if (values) {
        for (const blueprint::Panel& p : shown.panels) {
            if (const std::optional<caliper_builder::PickFields> pk = values->last_pick(p.id)) {
                nlohmann::json pj = caliper_builder::pick_fields_json(*pk);
                if (panel_selection_spaces) {
                    if (const auto sit = panel_selection_spaces->find(p.id);
                        sit != panel_selection_spaces->end() && !sit->second.empty()) {
                        pj["space"] = sit->second;
                    }
                }
                input.selections[p.id] = std::move(pj);
            }
        }
    }
    input.hovered = (hovered && hovered->is_object()) ? *hovered : nlohmann::json(nullptr);
    if (key_spaces) {
        input.key_spaces = *key_spaces;
        input.picks_global_version = picks_global_version;
        input.picks_next_seq = picks_next_seq;
    }
    if (prior_implicit_hovers) {
        input.prior_implicit_hovers = *prior_implicit_hovers;
    }
    if (caliper_audio::enabled()) {
        input.audio.enabled = true;
        input.audio.clips = ui_data.audio.clips;
        if (input.audio.clips.empty()) {
            for (const auto& [slot, rs] : ui_data.raw_sources) {
                caliper_ui::UiAudioClipMeta meta;
                if (audio_clip_meta_from_tensor(rs.tensor, &meta)) {
                    input.audio.clips[slot] = meta;
                }
            }
        }
        if (input.audio.clips.size() == 1) {
            input.audio.active_source = input.audio.clips.begin()->first;
        }
    }
    return input;
}

struct PackedPanelPoint {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    std::uint32_t rgba = 0;
    float scale = 1.0f;
};
static_assert(sizeof(PackedPanelPoint) == 20, "PackedPanelPoint must be tightly packed (20 bytes)");

std::string grid_hover_text(const PreparedGrid& G, const ImRect& content, const BlueprintLook& L, bool is_image) {
    if (G.rows <= 0 || G.cols <= 0 || G.source_rows <= 0 || G.source_cols <= 0) return {};
    const ImVec2 m = ImGui::GetIO().MousePos;
    if (!ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) || !content.Contains(m)) return {};
    const float afs = std::max(8.0f, L.mono_size - 1.0f);
    const float k = afs / 10.5f;
    float bar_label_w = 0.0f;
    if (!is_image && std::isfinite(G.vmin) && std::isfinite(G.vmax) && G.vmax > G.vmin) {
        const float est_h = content.GetHeight() - 48.0f * k;
        const int n = std::max(2, static_cast<int>(est_h / (48.0f * k)));
        const double raw = (static_cast<double>(G.vmax) - static_cast<double>(G.vmin)) / static_cast<double>(n);
        const double mag = std::pow(10.0, std::floor(std::log10(raw)));
        const double r = raw / mag;
        const double step = (r < 1.5 ? 1.0 : r < 3.0 ? 2.0 : r < 7.0 ? 5.0 : 10.0) * mag;
        int count = 0;
        for (double t = std::ceil(G.vmin / step - 1e-9) * step; t <= G.vmax + step * 1e-9 && count < 32;
             t += step, ++count) {
            const double tv = std::fabs(t) < step * 1e-9 ? 0.0 : t;
            bar_label_w = std::max(bar_label_w, text_size(L.mono, afs, blueprint_fmt4(tv)).x);
        }
    }
    const float ml = 46.0f * k;
    const float mt = 16.0f * k;
    const float mb = 32.0f * k;
    const float mr = is_image ? 10.0f * k : 26.0f * k + (bar_label_w > 0.0f ? 6.0f * k + bar_label_w : 0.0f);
    float ax = ml;
    float ay = mt;
    float aw = content.GetWidth() - ml - mr;
    float ah = content.GetHeight() - mt - mb;
    if (aw < 4.0f || ah < 4.0f) return {};
    const double W = G.source_cols;
    const double H = G.source_rows;
    if (is_image) {
        const double kf = std::min(static_cast<double>(aw) / W, static_cast<double>(ah) / H);
        const float iw = static_cast<float>(W * kf);
        const float ih = static_cast<float>(H * kf);
        ax += std::floor((aw - iw) * 0.5f);
        ay += std::floor((ah - ih) * 0.5f);
        aw = iw;
        ah = ih;
    }
    ax = std::round(ax);
    ay = std::round(ay);
    aw = std::round(aw);
    ah = std::round(ah);
    if (aw < 2.0f || ah < 2.0f) return {};
    const float lx = m.x - content.Min.x;
    const float ly = m.y - content.Min.y;
    if (lx < ax || ly < ay || lx >= ax + aw || ly >= ay + ah) return {};
    const float sx = aw / static_cast<float>(W);
    const float sy = ah / static_cast<float>(H);
    const int col = std::clamp(static_cast<int>((lx - ax) / sx), 0, G.source_cols - 1);
    const int row = std::clamp(static_cast<int>((ly - ay) / sy), 0, G.source_rows - 1);
    const int gr = std::clamp(row / std::max(1, G.stride_r), 0, G.rows - 1);
    const int gc = std::clamp(col / std::max(1, G.stride_c), 0, G.cols - 1);
    char buf[160];
    if (!G.values.empty()) {
        const std::size_t idx = static_cast<std::size_t>(gr) * static_cast<std::size_t>(G.cols) + static_cast<std::size_t>(gc);
        const double val = idx < G.values.size() ? G.values[idx] : 0.0;
        std::snprintf(buf, sizeof buf, "(%d, %d)\nvalue %s", row, col, blueprint_fmt4(val).c_str());
        return std::string(buf);
    }
    const std::size_t off =
        (static_cast<std::size_t>(gr) * static_cast<std::size_t>(G.cols) + static_cast<std::size_t>(gc)) * 4u;
    if (off + 3u < G.rgba.size()) {
        std::snprintf(buf, sizeof buf, "(%d, %d)\nrgba %u %u %u %u", row, col,
                      G.rgba[off], G.rgba[off + 1], G.rgba[off + 2], G.rgba[off + 3]);
        return std::string(buf);
    }
    return {};
}

// Lowers all eight frozen declarative panel primitives to built-in stock UI pieces
// (`panel_<primitive>@1`) executed inside a persistent per-context `UiPanelHost`.
void draw_panel_component(
    BlueprintPanelView& view,
    const ImRect& content,
    const BlueprintLook& L,
    BlueprintTextures& textures,
    bool has_progress) {
    const PreparedPanel& p = view.data;
    const std::string_view comp_name = panel_component_name(p.primitive);
    if (comp_name.empty()) return;
    const LibraryUiComponent* comp = find_library_ui_component(comp_name);
    if (!comp) return;

    ImGui::PushID(p.id.c_str());
    const ImGuiID host_id = ImGui::GetID("##component_kit_panel_host");
    ImGui::PopID();

    caliper_ui::UiPanelHost* host = acquire_component_host(host_id, *comp, p.id, view.scene_provider);
    if (!host) return;

    caliper_ui::UiFrameInput input;
    input.panel_id = p.id;
    input.width = content.GetWidth();
    input.height = content.GetHeight();
    const float dt = ImGui::GetIO().DeltaTime;
    input.dt = (dt > 0.0f && std::isfinite(dt)) ? dt : (1.0f / 60.0f);
    input.frame = static_cast<std::uint64_t>(std::max(0, ImGui::GetFrameCount()));
    input.flush_padding = true;
    if (view.key_spaces) input.key_spaces = *view.key_spaces;

    nlohmann::json props = nlohmann::json::object();
    bool stock_plot_selection = false;

    switch (p.primitive) {
        case blueprint::Primitive::series: {
            const PreparedSeries& S = p.series;
            props["x_label"] = p.x_label;
            props["y_label"] = p.y_label;
            props["x_name"] = S.x_name.empty() ? std::string("x") : S.x_name;
            props["x_log"] = p.x_log;
            props["y_log"] = p.y_log;
            props["has_x_range"] = p.has_x_range;
            props["has_y_range"] = p.has_y_range;
            props["x_range_0"] = p.x_range[0];
            props["x_range_1"] = p.x_range[1];
            props["y_range_0"] = p.y_range[0];
            props["y_range_1"] = p.y_range[1];
            props["fit"] = view.fit_frames > 0;
            const bool allow_sel = view.selection != nullptr;
            props["allow_select"] = allow_sel;
            if (allow_sel) {
                stock_plot_selection = true;
                const bool sel_active = !view.selection->empty() && view.selection->panel == p.id;
                props["sel_active"] = sel_active;
                if (sel_active) {
                    props["sel_x0"] = view.selection->x0;
                    props["sel_x1"] = view.selection->x1;
                }
            }
            nlohmann::json lines = nlohmann::json::array();
            for (std::size_t i = 0; i < S.lines.size(); ++i) {
                const SeriesLine& l = S.lines[i];
                const std::string slot = "s" + std::to_string(i);
                const std::size_t cidx = (view.key ? view.key->index(l.name) : i) + 1u;
                lines.push_back({{"slot", slot}, {"name", l.name}, {"color_idx", cidx}});
                input.series[slot] = caliper_ui::UiSeriesData{l.x, l.y};
            }
            props["lines"] = std::move(lines);
            if (view.blueprint_panel && view.instruments) {
                input.plot_overlay_hook = [&view]() {
                    draw_cursor_line(*view.blueprint_panel, *view.instruments);
                    draw_plot_annotations(*view.blueprint_panel, *view.instruments);
                };
            }
            break;
        }
        case blueprint::Primitive::histogram: {
            const PreparedHistogram& H = p.histogram;
            props["x_label"] = p.x_label;
            props["y_label"] = p.y_label;
            props["y_log"] = p.y_log;
            props["lo"] = H.lo;
            props["hi"] = H.hi;
            props["fit"] = view.fit_frames > 0;
            const std::size_t B = H.counts.size();
            const double w = B ? (H.hi - H.lo) / static_cast<double>(B) : 1.0;
            caliper_ui::UiSeriesData hist;
            hist.x.resize(B);
            hist.y.resize(B);
            for (std::size_t i = 0; i < B; ++i) {
                hist.x[i] = H.lo + (static_cast<double>(i) + 0.5) * w;
                hist.y[i] = H.counts[i];
            }
            input.series["hist"] = std::move(hist);
            if (view.blueprint_panel && view.instruments) {
                input.plot_overlay_hook = [&view]() {
                    draw_plot_annotations(*view.blueprint_panel, *view.instruments);
                };
            }
            break;
        }
        case blueprint::Primitive::heatmap:
        case blueprint::Primitive::image: {
            const bool is_image = (p.primitive == blueprint::Primitive::image);
            const PreparedGrid& G = p.grid;
            if (!view.texture && !G.rgba.empty()) view.texture = textures.create(G.cols, G.rows, G.rgba.data());
            if (G.rows <= 0 || G.cols <= 0) return;
            props["rows"] = G.rows;
            props["cols"] = G.cols;
            props["source_rows"] = G.source_rows;
            props["source_cols"] = G.source_cols;
            props["x_label"] = p.x_label;
            props["y_label"] = p.y_label;
            if (!is_image) {
                const auto& cnames = blueprint::colormap_names();
                const int ci = std::clamp(G.colormap, 0, static_cast<int>(cnames.size()) - 1);
                props["colormap"] = cnames[static_cast<std::size_t>(ci)];
                props["vmin"] = static_cast<double>(G.vmin);
                props["vmax"] = static_cast<double>(G.vmax);
            }
            props["hover_text"] = grid_hover_text(G, content, L, is_image);
            caliper_ui::UiRawSource rs;
            rs.source_id = p.id + ".grid";
            rs.serial = view.version;
            rs.dtype = caliper_ui::UiRawDType::u8;
            rs.shape = {static_cast<std::int64_t>(G.rows), static_cast<std::int64_t>(G.cols), 4};
            rs.data = G.rgba.empty() ? nullptr : G.rgba.data();
            rs.byte_len = G.rgba.size();
            rs.external_texture = view.texture;
            input.raw_sources["grid"] = std::move(rs);
            break;
        }
        case blueprint::Primitive::points: {
            const PreparedPoints& P = p.points;
            const std::size_t n = std::min(P.x.size(), P.y.size());
            double x0 = std::numeric_limits<double>::infinity();
            double x1 = -std::numeric_limits<double>::infinity();
            double y0 = std::numeric_limits<double>::infinity();
            double y1 = -std::numeric_limits<double>::infinity();
            double z0 = std::numeric_limits<double>::infinity();
            double z1 = -std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < n; ++i) {
                if (std::isfinite(P.x[i])) {
                    x0 = std::min(x0, static_cast<double>(P.x[i]));
                    x1 = std::max(x1, static_cast<double>(P.x[i]));
                }
                if (std::isfinite(P.y[i])) {
                    y0 = std::min(y0, static_cast<double>(P.y[i]));
                    y1 = std::max(y1, static_cast<double>(P.y[i]));
                }
                if (P.three_d && i < P.z.size() && std::isfinite(P.z[i])) {
                    z0 = std::min(z0, static_cast<double>(P.z[i]));
                    z1 = std::max(z1, static_cast<double>(P.z[i]));
                }
            }
            if (!(x1 >= x0)) { x0 = -1.0; x1 = 1.0; }
            if (!(y1 >= y0)) { y0 = -1.0; y1 = 1.0; }
            if (!(z1 >= z0)) { z0 = -1.0; z1 = 1.0; }

            const caliper_ui::UiKeySpaceSnapshot* picks = nullptr;
            if (view.key_spaces) {
                const auto it = view.key_spaces->find(view.points_key_space);
                if (it != view.key_spaces->end()) picks = &it->second;
            }
            const auto pick_version = picks ? picks->version + (picks->mask ? picks->mask->version : 0) : 0;
            if (!view.packed_points || view.packed_points_version != view.version ||
                view.packed_points_pick_version != pick_version) {
                auto bytes = std::make_shared<std::vector<uint8_t>>(n * sizeof(PackedPanelPoint));
                auto* dst = reinterpret_cast<PackedPanelPoint*>(bytes->data());
                for (std::size_t i = 0; i < n; ++i) {
                    dst[i].x = P.x[i];
                    dst[i].y = P.y[i];
                    dst[i].z = (P.three_d && i < P.z.size()) ? P.z[i] : 0.0f;
                    dst[i].rgba = (i < P.rgba.size()) ? static_cast<std::uint32_t>(P.rgba[i])
                                                      : static_cast<std::uint32_t>(L.flat_point);
                    const auto key = caliper_ui::UiPickKey::from_int(static_cast<std::int64_t>(i * P.stride));
                    if (picks && picks->is_key_selected(key)) dst[i].rgba = sternbild::col::bronze;
                    else if (picks && picks->is_key_hovered(key)) dst[i].rgba = sternbild::col::focus;
                    const float sc = (i < P.scale.size() && std::isfinite(P.scale[i]) && P.scale[i] > 0.0f)
                        ? P.scale[i]
                        : 1.0f;
                    dst[i].scale = sc;
                }
                view.packed_points = std::move(bytes);
                view.packed_points_version = view.version;
                view.packed_points_pick_version = pick_version;
            }

            if (view.packed_points && !view.packed_points->empty()) {
                caliper_ui::UiRawSource rs;
                rs.source_id = view.points_key_space.empty() ? p.id + ".points" : view.points_key_space;
                rs.serial = view.version;
                rs.dtype = caliper_ui::UiRawDType::f32;
                rs.shape = {static_cast<std::int64_t>(n), 5};
                rs.data = view.packed_points->data();
                rs.byte_len = view.packed_points->size();
                rs.row_stride = sizeof(PackedPanelPoint);
                rs.column_names = {"x", "y", "z", "rgba", "scale"};
                rs.field_offsets = {0u, 4u, 8u, 12u, 16u};
                rs.field_dtypes = {
                    caliper_ui::UiRawDType::f32,
                    caliper_ui::UiRawDType::f32,
                    caliper_ui::UiRawDType::f32,
                    caliper_ui::UiRawDType::u32,
                    caliper_ui::UiRawDType::f32,
                };
                rs.owner = view.packed_points;
                input.raw_sources["points"] = std::move(rs);
            }

            const auto& cnames = blueprint::colormap_names();
            const int ci = std::clamp(P.colormap, 0, static_cast<int>(cnames.size()) - 1);
            props["three_d"] = P.three_d;
            props["has_rgba"] = !P.rgba.empty();
            props["has_pick_colors"] = picks != nullptr;
            props["has_scale"] = !P.scale.empty();
            props["x_label"] = p.x_label;
            props["y_label"] = p.y_label;
            props["z_label"] = p.z_label;
            props["color_name"] = P.color_name;
            props["colormap"] = cnames[static_cast<std::size_t>(ci)];
            props["cmin"] = static_cast<double>(P.cmin);
            props["cmax"] = static_cast<double>(P.cmax);
            props["point_size"] = static_cast<double>(caliper_live_views::point_size_px(static_cast<uint64_t>(n), L.text_scale));
            props["fit"] = view.fit_frames > 0;
            props["x_min"] = x0;
            props["x_max"] = x1;
            props["y_min"] = y0;
            props["y_max"] = y1;
            props["z_min"] = z0;
            props["z_max"] = z1;
            nlohmann::json classes = nlohmann::json::array();
            for (int c : P.classes) classes.push_back(c);
            props["classes"] = std::move(classes);

            if (!P.three_d) {
                const bool allow_sel = view.selection != nullptr;
                props["allow_select"] = allow_sel;
                if (allow_sel) {
                    stock_plot_selection = true;
                    const bool sel_active = !view.selection->empty() && view.selection->panel == p.id &&
                                            view.selection->kind == BlueprintSelection::Kind::points;
                    props["sel_active"] = sel_active;
                    if (sel_active) {
                        props["sel_x0"] = view.selection->x0;
                        props["sel_x1"] = view.selection->x1;
                        props["sel_y0"] = view.selection->y0;
                        props["sel_y1"] = view.selection->y1;
                    }
                }
                if (view.blueprint_panel && view.instruments) {
                    input.plot_overlay_hook = [&view]() {
                        draw_plot_annotations(*view.blueprint_panel, *view.instruments);
                    };
                }
            }
            break;
        }
        case blueprint::Primitive::table: {
            const PreparedTable& T = p.table;
            const int ncols = static_cast<int>(std::min<std::size_t>(T.columns.size(), 64));
            if (ncols <= 0) return;
            if (!view.table_rows_json || view.table_rows_version != view.version) {
                auto arr = std::make_shared<nlohmann::json>(nlohmann::json::array());
                for (const auto& row : T.cells) {
                    nlohmann::json jr = nlohmann::json::array();
                    for (int i = 0; i < ncols; ++i) {
                        jr.push_back(static_cast<std::size_t>(i) < row.size() ? row[static_cast<std::size_t>(i)] : std::string());
                    }
                    arr->push_back(std::move(jr));
                }
                view.table_rows_json = std::move(arr);
                view.table_rows_version = view.version;
            }
            const float pad = std::round(18.0f * L.text_scale);
            nlohmann::json cols = nlohmann::json::array();
            nlohmann::json numeric = nlohmann::json::array();
            nlohmann::json widths = nlohmann::json::array();
            nlohmann::json swatches = nlohmann::json::array();
            for (int i = 0; i < ncols; ++i) {
                const std::string& cname = T.columns[static_cast<std::size_t>(i)];
                const bool is_num = static_cast<std::size_t>(i) < T.numeric.size() && T.numeric[static_cast<std::size_t>(i)];
                float w = text_size(L.ui, L.small_size, cname).x * 1.25f + 10.0f * L.text_scale;
                for (std::size_t r = 0; r < std::min<std::size_t>(T.cells.size(), 200); ++r) {
                    if (static_cast<std::size_t>(i) < T.cells[r].size())
                        w = std::max(w, text_size(L.mono, L.mono_size, T.cells[r][static_cast<std::size_t>(i)]).x);
                }
                cols.push_back(cname);
                numeric.push_back(is_num);
                widths.push_back(std::round(w + pad));
                if (view.key) {
                    std::size_t cidx = 0;
                    if (view.key->find_index(cname, &cidx)) {
                        swatches.push_back({{"col", i + 1}, {"color_idx", cidx + 1u}, {"right", is_num}});
                    }
                }
            }
            props["columns"] = std::move(cols);
            props["numeric"] = std::move(numeric);
            props["widths"] = std::move(widths);
            props["swatches"] = std::move(swatches);
            props["cell_pad_x"] = ImGui::GetStyle().CellPadding.x;
            props["scrollbar_w"] = ImGui::GetStyle().ScrollbarSize;
            props["row_height"] = sternbild::metric::row;
            props["row_count"] = T.cells.size();

            caliper_ui::UiRawSource rs;
            rs.source_id = p.id + ".rows";
            rs.serial = view.version;
            rs.column_names.assign(T.columns.begin(), T.columns.begin() + ncols);
            rs.table_rows = view.table_rows_json.get();
            rs.owner = view.table_rows_json;
            input.raw_sources["rows"] = std::move(rs);
            break;
        }
        case blueprint::Primitive::text: {
            const PreparedText& X = p.text;
            const bool is_bound = X.bound && view.blueprint_panel && view.blueprint_panel->options.bound_text;
            props["bound"] = is_bound;
            props["text"] = X.text;
            props["has_value"] = X.has_value;
            props["value"] = X.value;
            if (is_bound) {
                static const BlueprintLiveHost no_session;
                const BlueprintLiveHost& live = view.instruments ? *view.instruments : no_session;
                std::map<std::string, nlohmann::json> extra;
                if (view.blueprint_panel->bind.count("value")) extra["value"] = X.value_json;
                props["bound_value"] = blueprint_bound_text_string(*view.blueprint_panel->options.bound_text, live, extra);
            }
            break;
        }
        case blueprint::Primitive::scene: {
            props["has_scene"] = static_cast<bool>(view.scene);
            props["has_progress"] = has_progress;
            props["scene_name"] = p.scene;
            if (view.scene) {
                input.scene_delegate_hook = [&view](float x0, float y0, float x1, float y1) -> bool {
                    return view.scene(ImRect(ImVec2(x0, y0), ImVec2(x1, y1)));
                };
            }
            break;
        }
        case blueprint::Primitive::ui:
            return;
    }

    input.props = std::move(props);
    const caliper_ui::UiPanelDrawOutput out =
        host->draw(content.Min, content.Max, input, component_ui_look(L), stock_plot_selection);
    record_component_draw_output(host_id, out);
    if (!out.plots3d.empty()) view.points_view = out.plots3d.back();

    if (view.selection) {
        BlueprintSelection& sel = *view.selection;
        for (const caliper_ui::UiCommandCall& cmd : out.commands) {
            if (cmd.name != "kit.panel_selection" || !cmd.args.is_object()) continue;
            if (cmd.args.value("clear", false)) {
                if (sel.panel == p.id) sel = {};
                continue;
            }
            const std::string kind = cmd.args.value("kind", std::string());
            if (kind == "range") {
                sel = {};
                sel.kind = BlueprintSelection::Kind::range;
                sel.panel = p.id;
                sel.x0 = cmd.args.value("x0", 0.0);
                sel.x1 = cmd.args.value("x1", 0.0);
            } else if (kind == "points") {
                sel = {};
                sel.kind = BlueprintSelection::Kind::points;
                sel.panel = p.id;
                sel.x0 = cmd.args.value("x0", 0.0);
                sel.x1 = cmd.args.value("x1", 0.0);
                sel.y0 = cmd.args.value("y0", 0.0);
                sel.y1 = cmd.args.value("y1", 0.0);
            }
        }
    }
}

struct BlueprintPanelBands {
    ImRect header;
    ImRect band;
    ImRect content;
};

BlueprintPanelBands blueprint_panel_bands(const ImRect& rect, const BlueprintLook& L, bool show_title, float band,
                                          blueprint::Primitive primitive) {
    BlueprintPanelBands b;
    const float s = L.text_scale;
    const float pad = std::round(8.0f * s);
    const float hh = blueprint_panel_strip_height(L, show_title, rect.GetHeight());
    b.header = ImRect(rect.Min, ImVec2(rect.Max.x, rect.Min.y + hh));
    const float bh = std::max(0.0f, std::min(std::round(band), rect.Max.y - b.header.Max.y));
    b.band = ImRect(ImVec2(rect.Min.x, b.header.Max.y), ImVec2(rect.Max.x, b.header.Max.y + bh));
    const float top = b.band.Max.y;
    const float py = std::round(6.0f * s);
    if (primitive == blueprint::Primitive::table) {
        // A table runs to the panel's bottom edge, under the title's margin.
        b.content = ImRect(ImVec2(rect.Min.x + pad, top + 1.0f), ImVec2(rect.Max.x - pad, rect.Max.y));
    } else {
        b.content = ImRect(ImVec2(rect.Min.x + pad, top + py), ImVec2(rect.Max.x - pad, rect.Max.y - py));
    }
    return b;
}


float draw_panel_title(ImDrawList* dl, const ImRect& strip, const BlueprintLook& L, const std::string& title,
                       bool preview = false) {
    const float s = L.text_scale, pad = std::round(8.0f * s);
    const float tag_w = preview ? preview_tag_width(L) + std::round(12.0f * s) : 0.0f;
    const float avail = strip.GetWidth() - 2.0f * pad - tag_w;
    const std::string visible = fit_text(L.ui, L.ui_size, title, avail);
    const ImVec2 ts = text_size(L.ui, L.ui_size, visible);
    if (!visible.empty())
        text_at(dl, L.ui, L.ui_size, ImVec2(strip.Min.x + pad, strip.Min.y + (strip.GetHeight() - ts.y) * 0.5f),
                L.text, visible);
    float end = strip.Min.x + pad + ts.x;
    if (tag_w > 0.0f && avail > 0.0f) {
        const float th = text_size(L.ui, L.small_size, "P").y;
        preview_tag(dl, L, ImVec2(std::round(end + 12.0f * s), std::round(strip.Min.y + (strip.GetHeight() - th) * 0.5f)));
        end += tag_w;
    }
    return end;
}

void draw_panel_header_info(ImDrawList* dl, const ImRect& rect, const BlueprintLook& L, std::string_view raw_info,
                            const std::optional<caliper_alive::PanelHeaderFreshness>& fresh) {
    const float hh = rect.GetHeight();
    const std::string clean_info = caliper_alive::sanitize_view_header_info(raw_info);
    const float avail_w = rect.GetWidth();
    if (fresh && !fresh->step_text.empty() && avail_w > 0.0f) {
        std::string tail;
        if (fresh->is_behind && !fresh->age_text.empty()) tail += " \xC2\xB7 " + fresh->age_text;
        if (!clean_info.empty()) tail += " \xC2\xB7 " + clean_info;
        const ImVec2 step_sz = text_size(L.mono, L.mono_size, fresh->step_text);
        const ImU32 step_col = fresh->is_behind ? sternbild::col::primary_action : L.faint;
        if (step_sz.x <= avail_w) {
            const std::string fit_tail =
                tail.empty() ? std::string() : fit_text(L.mono, L.mono_size, tail, avail_w - step_sz.x);
            const ImVec2 tail_sz =
                fit_tail.empty() ? ImVec2(0.0f, 0.0f) : text_size(L.mono, L.mono_size, fit_tail);
            const float draw_x = rect.Max.x - (step_sz.x + tail_sz.x);
            text_at(dl, L.mono, L.mono_size, ImVec2(draw_x, rect.Min.y + (hh - step_sz.y) * 0.5f),
                    step_col, fresh->step_text);
            if (!fit_tail.empty()) {
                text_at(dl, L.mono, L.mono_size,
                        ImVec2(draw_x + step_sz.x, rect.Min.y + (hh - tail_sz.y) * 0.5f), L.faint, fit_tail);
            }
        } else {
            const std::string fit_step = fit_text(L.mono, L.mono_size, fresh->step_text, avail_w);
            if (!fit_step.empty()) {
                const ImVec2 is = text_size(L.mono, L.mono_size, fit_step);
                text_at(dl, L.mono, L.mono_size, ImVec2(rect.Max.x - is.x, rect.Min.y + (hh - is.y) * 0.5f),
                        step_col, fit_step);
            }
        }
    } else if (!clean_info.empty()) {
        const std::string info = fit_text(L.mono, L.mono_size, clean_info, avail_w);
        if (!info.empty()) {
            const ImVec2 is = text_size(L.mono, L.mono_size, info);
            text_at(dl, L.mono, L.mono_size, ImVec2(rect.Max.x - is.x, rect.Min.y + (hh - is.y) * 0.5f),
                    L.faint, info);
        }
    }
}

std::optional<std::int64_t> displayed_ui_step(const caliper_ui::UiPanelDrawOutput* output) {
    return output && (output->published || output->kept_last_good_frame) ? output->shown_step : std::nullopt;
}

[[maybe_unused]] std::optional<caliper_alive::PanelHeaderFreshness> displayed_ui_header(
    std::string_view id, const caliper_ui::UiPanelDrawOutput* output) {
    const auto step = displayed_ui_step(output);
    if (!step) return std::nullopt;
    const std::string text = "step " + std::to_string(*step);
    auto fresh = caliper_alive::query_panel_header_freshness(id);
    if (fresh && fresh->step_text == text) return fresh;
    return caliper_alive::PanelHeaderFreshness{text, {}, false};
}

#ifndef __EMSCRIPTEN__
void draw_ui_panel_header(ImDrawList* dl, const ImRect& strip, const BlueprintLook& L, const std::string& title,
                          std::string_view info, const caliper_ui::UiPanelDrawOutput* output,
                          const std::optional<caliper_alive::PanelHeaderFreshness>& fresh) {
    if (output && output->held_mark && !output->running) {
        draw_blueprint_held_title(dl, strip, title, *output, L);
        return;
    }
    dl->PushClipRect(strip.Min, strip.Max, true);
    const float left = draw_panel_title(dl, strip, L, title) + 14.0f * L.text_scale;
    const float right = strip.Max.x - std::round(8.0f * L.text_scale);
    draw_panel_header_info(dl, ImRect(ImVec2(left, strip.Min.y), ImVec2(right, strip.Max.y)), L, info, fresh);
    dl->PopClipRect();
}
#endif

}  // namespace

#ifndef __EMSCRIPTEN__
void draw_blueprint_held_title(ImDrawList* dl, const ImRect& strip, const std::string& title,
                               const caliper_ui::UiPanelDrawOutput& output, const BlueprintLook& L) {
    // Reserve the full retained step before fitting the title. The stage can
    // use only the room left by the title and the step.
    const auto step = displayed_ui_step(&output);
    const float s = L.text_scale, pad = std::round(8.0f * s), dot = std::round(3.0f * s);
    dl->PushClipRect(strip.Min, strip.Max, true);
    if (step) {
        const std::string head = "Step " + std::to_string(*step);
        const ImVec2 size = text_size(L.mono, L.mono_size, head);
        const float title_width = strip.GetWidth() - size.x - 3.0f * pad - 2.0f * dot - std::round(14.0f * s);
        const auto visible = fit_text(L.ui, L.ui_size, title, title_width);
        if (title_width >= 0.0f && draw_held_title_mark(dl, strip, visible, step, output.held_stage, L)) {
            draw_panel_title(dl, strip, L, visible);
        } else if (size.x <= strip.GetWidth()) {
            // Even the compact mark has no room. Use the strip for the full step alone.
            const float x = std::max(strip.Min.x, strip.Max.x - pad - size.x);
            const float y = strip.Min.y + (strip.GetHeight() - size.y) * 0.5f;
            dl->AddText(font_or_current(L.mono), L.mono_size, ImVec2(x, y), L.accent, head.c_str());
        } else {
            draw_panel_title(dl, strip, L, title);
        }
    } else {
        draw_panel_title(dl, strip, L, title);
        draw_held_title_mark(dl, strip, title, {}, output.held_stage, L);
    }
    dl->PopClipRect();
}
#endif

BlueprintPanelFrame draw_blueprint_panel(BlueprintPanelView& view, const ImRect& rect, const BlueprintLook& L, BlueprintTextures& textures,
                               float band, const std::function<float(const BlueprintPanelFrame&)>& header_right) {
    BlueprintPanelFrame f;
    if (caliper_load::file) load_frame().panel();
    f.id = view.data.id;
    f.rect = rect;
    f.preview = view.preview;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float s = L.text_scale;
    dl->AddRectFilled(rect.Min, rect.Max, L.ground);

    // The title strip: the title on the left, the info string in mono on the
    // right, cut first when they meet. A preview's strip carries the bronze
    // PREVIEW tag after its title and a bronze rule under it.
    // A tab has no strip: its tab carries the title and the tab bar its info.
    const BlueprintPanelBands bands = blueprint_panel_bands(rect, L, view.show_title, band, view.data.primitive);
    const float hh = bands.header.GetHeight();
    f.header = bands.header;
    f.header_text = f.header;
    if (hh > 0.0f && header_right)
        f.header_text.Max.x = std::clamp(header_right(f), f.header.Min.x, f.header.Max.x);
    const bool reserved = f.header_text.Max.x < f.header.Max.x;
    const float pad = std::round(8.0f * s);
    if (hh > 0.0f) {
        dl->AddRectFilled(f.header.Min, f.header.Max, L.plate);
        dl->AddRectFilled(ImVec2(rect.Min.x, f.header.Max.y - 1.0f), ImVec2(rect.Max.x, f.header.Max.y),
                          view.preview ? L.accent : L.rule_faint);
    }
    // A notice and a preview keep their normal title. Other native UI
    // strips wait for the drawn output even when the early title would fill them.
    const PanelState& notice = view.data.notice.ready() ? view.command_notice : view.data.notice;
    f.header_has_notice = hh > 0.0f && view.data.state.ready() && !notice.ready();
    f.ui_header_deferred = hh > 0.0f && view.data.state.ready() && view.defer_ui_header &&
                           !f.header_has_notice && !view.preview;
    if (hh > 0.0f && !f.ui_header_deferred) {
        if (reserved) dl->PushClipRect(f.header_text.Min, f.header_text.Max, true);
        const float left = draw_panel_title(dl, f.header_text, L, view.data.title, view.preview) + 14.0f * s;
        const float right = f.header_text.Max.x - pad;
        if (f.header_has_notice) {
            const std::string line = notice.label + "  " + notice.detail;
            f.notice = fit_text(L.mono, L.mono_size, line, right - left);
            if (!f.notice.empty()) {
                const ImVec2 size = text_size(L.mono, L.mono_size, f.notice);
                text_at(dl, L.mono, L.mono_size, ImVec2(right - size.x, rect.Min.y + (hh - size.y) * 0.5f),
                        L.accent, f.notice);
            }
        } else if (view.data.state.ready()) {
            const auto fresh = view.live_header && !view.held_sources && !view.preview
                ? caliper_alive::query_panel_header_freshness(view.data.id) : std::nullopt;
            draw_panel_header_info(dl, ImRect(ImVec2(left, rect.Min.y), ImVec2(right, f.header.Max.y)),
                                   L, view.data.info, fresh);
        }
        if (reserved) dl->PopClipRect();
    }

    // The band an overlay keeps free under the strip, then the content.
    f.band = bands.band;
    f.content = bands.content;
    if (f.content.GetWidth() < 8.0f || f.content.GetHeight() < 8.0f) return f;

    const auto state = view.data.state.kind;
    bool has_progress =
        view.progress && view.progress->active && state != PanelStateKind::offline && state != PanelStateKind::missing;
    std::optional<ViewLoading::PanelRunStage> panel_run_stage;
    if (view.progress && view.progress->active && !view.progress->error && state != PanelStateKind::missing)
        panel_run_stage = to_panel_run_stage(*view.progress);
    ViewLoading::PanelScope panel_scope(panel_run_stage ? &*panel_run_stage : nullptr);

    if (const auto* surface = state == PanelStateKind::offline ? LoadingRun::instead() : nullptr) {
        caliper_ui::draw_load_surface(f.content.Min, f.content.Max, *surface, to_ui_look(L));
        return f;
    }
    if (state == PanelStateKind::waiting) {
        const caliper::LoadStage stage{caliper::LoadStageId::frame, view.data.state.label};
        caliper_ui::draw_ui_loading_state(f.content.Min, f.content.Max, {}, to_ui_look(L), &stage);
        return f;
    }
    if (view.held_sources) ViewLoading::observe(view.source_gate, true);
    if (view.data.primitive != blueprint::Primitive::ui && !view.source_gate.complete() && !view.held_sources) {
        caliper_ui::draw_ui_loading_state(f.content.Min, f.content.Max, view.source_gate, to_ui_look(L));
        return f;
    }
    if (has_progress && !view.progress->error && is_panel_error_state(state)) {
        has_progress = false;
    }
    const bool keep_widget_surface =
        view.data.primitive == blueprint::Primitive::scene ||
        (view.data.primitive == blueprint::Primitive::ui && view.data.state.ready() &&
         (!view.progress || !view.progress->error));
    if (has_progress && !view.progress->translucent && !keep_widget_surface) {
        draw_progress_overlay(*view.progress, f.content, L);
        ImGui::SetCursorScreenPos(f.content.Min);
        ImGui::Dummy(ImVec2(0.0f, 0.0f));
    } else if (!view.data.state.ready()) {
        draw_state(view.data.state, f.content, L);
        if (has_progress) draw_progress_overlay(*view.progress, f.content, L);
        ImGui::SetCursorScreenPos(f.content.Min);
        ImGui::Dummy(ImVec2(0.0f, 0.0f));
    } else {
        bool ui_piece_hosted = false;
        ImGui::PushClipRect(f.content.Min, f.content.Max, true);
        ImGui::SetCursorScreenPos(f.content.Min);
        switch (view.data.primitive) {
            case blueprint::Primitive::series:
            case blueprint::Primitive::histogram:
            case blueprint::Primitive::heatmap:
            case blueprint::Primitive::image:
            case blueprint::Primitive::points:
            case blueprint::Primitive::table:
            case blueprint::Primitive::text:
                draw_panel_component(view, f.content, L, textures, has_progress);
                break;
            case blueprint::Primitive::scene: {
                ViewLoading scene(true);
                draw_panel_component(view, f.content, L, textures, has_progress);
                // A missing source supplies its own action, even before a program draws.
                if (scene.has_status()) has_progress = false;
                break;
            }
            case blueprint::Primitive::ui:
                if (view.ui) {
                    if (view.ui(f.content, L))
                        ui_piece_hosted = true;
                    else
                        draw_state({PanelStateKind::empty, "No UI piece", ""}, f.content, L);
                } else if (view.instruments && view.instruments->blueprint) {
                    // Offscreen single-panel render (panel.render): run one viewer-only frame.
                    const blueprint::Blueprint& shown = *view.instruments->blueprint;
                    const std::unique_ptr<caliper_builder::WorkspacePieces> pieces =
                        workspace_pieces(current_program_workspace());
                    if (const blueprint::Program* prog = find_ui_program(shown, view.data.id, *pieces)) {
                        const ResolvedUiProgram resolved =
                            resolve_ui_program(shown, *prog, *pieces);
                        caliper_ui::UiPanelHost host;
                        if (resolved.foreign_review.has_value()) {
                            caliper_ui::UiForeignReviewInfo info = *resolved.foreign_review;
                            info.allow_approve = false;
                            host.set_foreign_review(std::move(info));
                        } else if (!resolved.refusal.ok()) {
                            host.set_refused(resolved.program_id, resolved.refusal);
                        } else {
                            caliper_ui::UiFrameLimits lim;
                            lim.quality_frame_ms = caliper_ui::limits::kQualityFrameMs;
                            host.set_piece(resolved.program_id, resolved.piece_hash, resolved.source, lim);
                        }
                        const caliper_ui::UiFrameInput input = build_ui_frame_input(
                            shown, view.data.id, *prog, resolved, f.content, 1, /*viewer_only=*/true,
                            view.instruments->values, view.instruments->history, view.data.ui);
                        host.draw(f.content.Min, f.content.Max, input, to_ui_look(L));
                        ui_piece_hosted = true;
                    } else {
                        draw_state({PanelStateKind::empty, "No UI piece", ""}, f.content, L);
                    }
                } else {
                    draw_state({PanelStateKind::empty, "No UI piece", ""}, f.content, L);
                }
                break;
        }
        ImGui::PopClipRect();
        if (has_progress && !view.progress->error && (panel_scope.drew_loading_surface() || ui_piece_hosted))
            has_progress = false;
        if (has_progress) draw_progress_overlay(*view.progress, f.content, L);
    }
    // An item at the content's corner, so the child window's bounds come from
    // an item and not from a moved cursor (ImGui reports that as an error).
    ImGui::SetCursorScreenPos(f.content.Min);
    ImGui::Dummy(ImVec2(0.0f, 0.0f));
    if (view.fit_frames > 0) --view.fit_frames;
    return f;
}

// ---- the runtime ------------------------------------------------------------------------

bool blueprint_scene_event(const char* type, const std::string& panel_id, const std::string& scene,
                      const std::string& detail, caliper_builder::Event* out) {
    nlohmann::json fields = nlohmann::json::parse(detail, nullptr, false);
    if (!out || !fields.is_object()) return false;
    caliper_builder::Event ev;
    ev.kind = std::strcmp(type, "pick") == 0 ? caliper_builder::EventKind::pick : caliper_builder::EventKind::select;
    ev.panel = panel_id;
    ev.view = scene;
    ev.origin = "ui";
    if (ev.kind == caliper_builder::EventKind::select && fields.empty())
        fields = {{"entities", nlohmann::json::array()}, {"truncated", false}};   // the selection was cleared
    ev.fields = std::move(fields);
    *out = std::move(ev);
    return true;
}

// The scene of a panel's entities (design/instrument-interface.md, Scene Entities): what they
// built last, and the scene view that the panel owns, on a backend of the graphics layer from the
// runtime's scene layer, made at the first draw.
struct EntityPanel {
    BlueprintScene scene;
    std::unique_ptr<caliper_live_views::SceneView> view;
    std::vector<std::string> drawn;               // the paths written into the view
    std::vector<std::string> marks_drawn;         // the annotations' paths written into the view
    std::string marks_key;                        // what the annotations drew last
    bool dirty = true;                            // built again since the view took it
    std::string notice;                           // why no view could start
    caliper_scene::StartingCamera start;          // the panel's view_camera, applied when it changes
    bool start_set = false;
};

// The gesture and pick state of each scene panel, and the scenes of panels with entities, by id.
struct BlueprintRuntime::SceneStates {
    std::unique_ptr<caliper_gfx::Backend> gfx;
    caliper_gfx::Backend* backend = nullptr;
    const caliper_gfx::ProgramDesc* programs = nullptr;
    ComponentBackendOpener fallback_opener;
    std::map<std::string, caliper_live_views::SceneRectState> by_panel;
    std::map<std::string, std::unique_ptr<EntityPanel>> entities;
    EntityPanel& entity(const std::string& id) {
        std::unique_ptr<EntityPanel>& p = entities[id];
        if (!p) p = std::make_unique<EntityPanel>();
        return *p;
    }
};

namespace {

// The programs of the blueprint's scene panels (draw/draw_host.h, design/programmable-graphics.md):
// one host for the app, with the linked selection that every program reads.
struct ProgramHost {
    caliper_draw::DrawHost host;
    std::map<std::string, caliper_draw::Selected> picked;   // the newest program pick of each panel
    std::int64_t last_step = -1;
    std::uint64_t moves = 0;
    std::function<std::string()> workspace;                 // the app's workspace folder, for its pieces
    std::map<std::string, std::string> seen_picks;          // each panel's last pick that the programs took
    // The runtimes whose event sink, and whose values and history, the host
    // reads: the last that gave each. Each takes back what it gave when it goes, so that no host
    // of the process reads the sink, the history or the values of a session that is gone.
    const void* events_owner = nullptr;
    const void* state_owner = nullptr;
};

// One status item for each program that the scene panels draw: half "draw" and its draw object.
std::vector<caliper_builder::ProgramStatus> drawn_items(const caliper_draw::DrawHost& host) {
    std::vector<caliper_builder::ProgramStatus> out;
    for (const auto& [id, s] : host.status()) {
        caliper_builder::ProgramStatus st;
        st.id = id;
        st.kind = "piece";
        st.host = "viewer";
        st.half = "draw";
        caliper_builder::DrawStatus d;
        d.state = caliper_draw::draw_status_json(s).value("state", std::string("waiting"));
        if (s.frame_ms >= 0) d.frame_ms = s.frame_ms;
        d.frame_limit_ms = s.frame_limit_ms;
        d.memory_bytes = s.memory_bytes;
        d.memory_limit_bytes = s.memory_limit_bytes;
        if (s.resource_step >= 0) d.resource_step = s.resource_step;
        d.draws = s.draws;
        d.instances = s.instances;
        if (!s.error.ok()) {
            d.error = caliper_builder::ProgramError{s.error.code, s.error.message, s.error.line, s.error.column};
            d.error_where = s.error.where;
        }
        if (!s.warning.ok()) {
            d.warning = caliper_builder::ProgramError{s.warning.code, s.warning.message, s.warning.line, s.warning.column};
            d.warning_where = s.warning.where;
        }
        if (s.pass >= 0) st.pass = static_cast<std::uint32_t>(s.pass);
        st.state = d.state;
        st.draw = std::move(d);
        out.push_back(std::move(st));
    }
    return out;
}

void init_program_host_resolver(ProgramHost* p, const caliper_builder::WorkspacePieces* snapshot_pieces = nullptr) {
    // A pin resolves to an inline piece of the blueprint, a piece of the app's workspace or one of
    // the built-in library.
    p->host.set_resolver([p, snapshot_pieces](const blueprint::Blueprint& s, const blueprint::Program& program, blueprint::Piece* out) {
        caliper_draw::Verdict v;
        if (!program.piece) {
            v.code = caliper_builder::programs::kPieceMissing;
            v.message = "The program " + program.id + " pins no piece.";
            return v;
        }
        auto folder_pieces = snapshot_pieces ? nullptr : workspace_pieces(p->workspace ? p->workspace() : std::string());
        const auto& pieces = snapshot_pieces ? *snapshot_pieces : *folder_pieces;
        caliper_builder::FoundPiece f = caliper_builder::resolve_blueprint_pin(
            caliper_builder::PieceLibrary::builtin(), pieces, s, *program.piece);
        if (f.error) {
            v.code = f.error.code;
            v.message = f.error.message;
            v.where = "piece";
            return v;
        }
        *out = std::move(f.piece);
        return v;
    });
}

ProgramHost& program_host() {
    static ProgramHost* h = [] {
        auto* p = new ProgramHost();
        init_program_host_resolver(p);
        return p;
    }();
    return *h;
}

std::string current_program_workspace() {
    ProgramHost& p = program_host();
    return p.workspace ? p.workspace() : std::string();
}

// The cursor of the step history for the programs, before a panel draws them.
void give_program_cursor(ProgramHost& p, const caliper_builder::StepHistorySource* history) {
    if (!history) return;
    const caliper_builder::CursorState c = history->frame_cursor();
    if (c.step != p.last_step && !c.live) ++p.moves;
    p.last_step = c.step;
    p.host.set_cursor({c.step, c.latest, c.live, p.moves});
}

// A pick event of a panel: a program's item becomes the panel's entry of the linked selection,
// the newest of all; another pick of the panel, or a cleared selection, removes the entry.
void note_program_pick(ProgramHost& p, const std::string& panel, const caliper_builder::Event& ev) {
    const bool cleared = ev.kind == caliper_builder::EventKind::select && ev.fields.value("entities", nlohmann::json::array()).empty();
    if (ev.kind != caliper_builder::EventKind::pick && !cleared) return;
    p.picked.erase(panel);
    const auto program = ev.fields.find("program");
    if (!cleared && program != ev.fields.end() && program->is_string()) {
        caliper_draw::Selected sel;
        bool found = false;
        if (caliper_draw::DrawFeed* feed = p.host.feed(panel))
            for (const caliper_draw::PanelProgram& pp : feed->programs())
                if (pp.instance.program == program->get<std::string>()) {
                    sel.pick = pp.pick_id;
                    found = true;
                }
        const auto item = ev.fields.find("item");
        if (found && item != ev.fields.end() && item->is_number_integer() && item->get<std::int64_t>() >= 0 &&
            item->get<std::int64_t>() <= 0xffffffffll) {
            sel.item = std::uint32_t(item->get<std::int64_t>());
            if (auto ix = ev.fields.find("index"); ix != ev.fields.end() && ix->is_array() && ix->size() == 4)
                for (std::size_t k = 0; k < 4; ++k)
                    if ((*ix)[k].is_number_integer()) sel.index[k] = std::int32_t((*ix)[k].get<std::int64_t>());
            for (auto& [other, s] : p.picked) s.flags &= ~1u;
            sel.flags = 1u;   // the newest pick
            p.picked[panel] = sel;
        }
    }
    std::vector<caliper_draw::Selected> all;
    for (const auto& [id, s] : p.picked)
        if (all.size() < caliper_builder::programs::kMaxSelected) all.push_back(s);
    p.host.set_selection(std::move(all));
}

// A pick that a command made, as selection.set does, reaches the programs as a click does: the
// panel's last pick in the value store, once each time it changes.
void sync_program_pick(ProgramHost& p, const std::string& panel, const caliper_builder::ValueStore* values) {
    if (!values) return;
    const std::optional<caliper_builder::PickFields> f = values->last_pick(panel);
    const nlohmann::json fields = f ? caliper_builder::pick_fields_json(*f) : nlohmann::json();
    std::string& seen = p.seen_picks[panel];
    const std::string key = fields.is_null() ? std::string() : fields.dump();
    if (key == seen) return;
    seen = key;
    caliper_builder::Event ev;
    if (f) {
        ev.kind = caliper_builder::EventKind::pick;
        ev.fields = fields;
    } else {
        ev.kind = caliper_builder::EventKind::select;
        ev.fields = {{"entities", nlohmann::json::array()}};
    }
    note_program_pick(p, panel, ev);
}

bool same_cursor_state(const caliper_builder::CursorState& a, const caliper_builder::CursorState& b) {
    return a.step == b.step && a.first == b.first && a.latest == b.latest &&
           a.live == b.live && a.playing == b.playing && std::fabs(a.speed - b.speed) <= 1e-12;
}

bool apply_ui_state_writes(const blueprint::Blueprint* shown,
                           const std::vector<caliper_ui::UiStateWrite>& writes,
                           caliper_builder::ValueStore* values,
                           caliper_builder::EventSink* events) {
    if (!values || writes.empty()) return false;
    bool changed = false;
    for (const caliper_ui::UiStateWrite& w : writes) {
        if (shown) {
            const blueprint::StateVar* st = shown->find_state(w.id);
            if (!st || !blueprint::state_value_problem(*st, w.value).empty()) continue;
        }
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = w.id;
        const std::uint64_t ver_before = values->version(ref);
        const caliper_builder::Error err =
            values->set_state(w.id, w.value, "ui_piece", caliper_builder::CommandOrigin::ui, events);
        if (err.ok() && values->version(ref) != ver_before) changed = true;
    }
    return changed;
}

bool apply_ui_pick_write(ProgramHost& ph, const std::string& panel_id, const caliper_ui::UiPickWrite& pick,
                         caliper_builder::ValueStore* values, caliper_builder::EventSink* events,
                         const std::vector<std::string>& cleared_panels = {},
                         const blueprint::Blueprint* shown = nullptr) {
    if (!values) return false;
    if (pick.clear) {
        std::vector<std::string> targets;
        auto add_target = [&](const std::string& pid) {
            if (!pid.empty() && std::find(targets.begin(), targets.end(), pid) == targets.end())
                targets.push_back(pid);
        };
        for (const std::string& pid : cleared_panels) add_target(pid);
        if (pick.space.empty()) {
            add_target(panel_id);
            if (shown) {
                for (const blueprint::Panel& p : shown->panels) {
                    if (values->last_pick(p.id).has_value()) add_target(p.id);
                }
            }
        } else if (targets.empty() && (pick.space == "default" || pick.space == panel_id)) {
            add_target(panel_id);
        }
        bool any_cleared = false;
        for (const std::string& pid : targets) {
            if (!values->last_pick(pid).has_value()) continue;
            values->clear_pick(pid);
            if (events) {
                caliper_builder::Event ev;
                ev.kind = caliper_builder::EventKind::select;
                ev.panel = pid;
                ev.origin = "ui";
                ev.fields = {{"entities", nlohmann::json::array()}, {"truncated", false}};
                events->push(std::move(ev));
            }
            sync_program_pick(ph, pid, values);
            any_cleared = true;
        }
        return any_cleared;
    }
    const caliper_builder::PickFields pf = pick_fields_from_ui_write(panel_id, pick.fields);
    if (events) {
        caliper_builder::Event ev;
        ev.kind = caliper_builder::EventKind::pick;
        ev.panel = panel_id;
        ev.origin = "ui";
        ev.fields = caliper_builder::pick_fields_json(pf);
        events->push(std::move(ev));
    }
    values->record_pick(panel_id, pf, caliper_builder::CommandOrigin::ui, events);
    sync_program_pick(ph, panel_id, values);
    return true;
}

bool apply_ui_cursor_writes(ProgramHost& ph, const std::vector<caliper_ui::UiCursorWrite>& writes,
                            caliper_builder::StepHistorySource* history,
                            caliper_builder::ValueStore* values,
                            caliper_builder::EventSink* events) {
    if (!history || writes.empty()) return false;
    const caliper_builder::CursorState start = history->cursor();
    const bool has_kept = !history->kept_steps().empty();
    bool any_step_set = false;
    for (const caliper_ui::UiCursorWrite& cw : writes) {
        if (cw.kind == caliper_ui::UiCursorWrite::Kind::step_delta) {
            if (!has_kept || cw.delta == 0) continue;
            history->step_cursor(static_cast<int>(cw.delta));
            any_step_set = true;
            continue;
        }
        caliper_builder::CursorState want = history->cursor();
        if (cw.speed) want.speed = *cw.speed;
        if (cw.step) want.step = *cw.step;
        if (cw.playing) want.playing = *cw.playing;
        if (cw.step && !cw.live.has_value()) {
            want.live = false;
            if (!cw.playing.has_value()) want.playing = false;
        } else if (cw.playing && *cw.playing && !cw.live.has_value()) {
            want.live = false;
        }
        if (cw.live) want.live = *cw.live;
        if (want.live) want.playing = false;
        const bool holds_or_moves =
            cw.step.has_value() || cw.playing.has_value() || (cw.live.has_value() && !*cw.live);
        if (holds_or_moves && !want.live && !has_kept) continue;
        if (cw.step) any_step_set = true;
        history->set_cursor(want);
    }
    const caliper_builder::CursorState after = history->cursor();
    if (same_cursor_state(start, after)) return false;
    if (values) values->set_cursor(after);
    give_program_cursor(ph, history);
    if (events) {
        const char* change = "moved";
        if (after.live && !start.live) change = "live";
        else if (after.playing && !start.playing) change = "playing";
        else if (after.step != start.step || any_step_set) change = "moved";
        else if ((!after.live && start.live) || (!after.playing && start.playing)) change = "held";
        caliper_builder::Event ev;
        ev.kind = caliper_builder::EventKind::cursor;
        ev.origin = "ui";
        ev.fields = {{"change", change},
                     {"step", after.step},
                     {"first", after.first},
                     {"latest", after.latest},
                     {"playing", after.playing},
                     {"speed", after.speed}};
        events->push(std::move(ev));
    }
    return true;
}

bool same_starting(const caliper_scene::StartingCamera& a, const caliper_scene::StartingCamera& b) {
    auto vec = [](const std::optional<caliper_scene::Vec3>& x, const std::optional<caliper_scene::Vec3>& y) {
        return x.has_value() == y.has_value() && (!x || (x->x == y->x && x->y == y->y && x->z == y->z));
    };
    return a.form == b.form && vec(a.target, b.target) && a.distance == b.distance && a.azimuth_deg == b.azimuth_deg &&
           a.elevation_deg == b.elevation_deg && a.entity == b.entity;
}

}  // namespace

namespace {

// The draw halves of the pieces that the scene panels draw, for program.status.
class AppDrawStatusHost final : public caliper_builder::DrawStatusHost {
public:
    std::vector<caliper_builder::ProgramStatus> status() const override { return drawn_items(program_host().host); }
};

}  // namespace

caliper_builder::DrawStatusHost* app_draw_status_host() {
    static AppDrawStatusHost host;
    return &host;
}

void set_program_workspace(std::function<std::string()> workspace) {
    program_host().workspace = std::move(workspace);
}

namespace {

// The entities of a panel whose source, or a source it derives from, holds a path step: their
// lines draw with path@1 (apply_entity_scene).
std::vector<std::string> path_entities(const blueprint::Blueprint& s, const blueprint::Panel& panel) {
    std::vector<std::string> out;
    for (const blueprint::Entity& e : panel.entities) {
        if (!e.source) continue;
        const blueprint::Source* src = s.find_source(*e.source);
        for (int hop = 0; src && hop < 64; ++hop) {
            const bool path = std::any_of(src->transforms.begin(), src->transforms.end(),
                                          [](const blueprint::Transform& t) { return t.op == blueprint::TransformOp::path; });
            if (path) {
                out.push_back(e.path);
                break;
            }
            src = src->from ? s.find_source(*src->from) : nullptr;
        }
    }
    return out;
}

}  // namespace

bool BlueprintRuntime::shared_scene_layer(caliper_gfx::Backend** backend,
                                         const caliper_gfx::ProgramDesc** programs, std::string* why) {
    if (!scenes_->backend) {
        if (scene_layer_) {
            if (!scene_layer_(&scenes_->gfx, &scenes_->backend, &scenes_->programs, why)) return false;
        } else {
            CaliperCore* core = core_ ? core_() : nullptr;
            if (core) {
                if (!caliper_live_views::open_layer(core, "scenes", &scenes_->gfx,
                        &scenes_->backend, &scenes_->programs, why)) return false;
            } else if (scenes_->fallback_opener) {
                if (!scenes_->fallback_opener(&scenes_->gfx, &scenes_->backend, &scenes_->programs)) return false;
            } else {
                return false;
            }
        }
    }
    *backend = scenes_->backend;
    *programs = scenes_->programs;
    return *backend && *programs;
}

caliper_live_views::SceneView* BlueprintRuntime::entity_view(const std::string& panel_id) {
    auto it = scenes_->entities.find(panel_id);
    if (it == scenes_->entities.end()) return nullptr;
    EntityPanel& ep = *it->second;
    if (!ep.view && ep.notice.empty()) {
        caliper_gfx::Backend* backend = nullptr;
        const caliper_gfx::ProgramDesc* programs = nullptr;
        std::string why;
        const bool ok = shared_scene_layer(&backend, &programs, &why);
        if (ok) {
            auto view = std::make_unique<caliper_live_views::SceneView>(*backend, programs);
            if (view->init(&why)) {
                view->set_box_fit(true);
                ep.view = std::move(view);
            }
        }
        if (!ep.view) {
            ep.notice = why.empty() ? "The scene cannot start here" : why;
        }
    }
    if (!ep.view) return nullptr;
    // The panel's starting camera; the walls of the box face away from it, so they follow.
    if (ep.start_set && !same_starting(ep.view->starting(), ep.start)) {
        ep.view->set_starting(ep.start);
        ep.dirty = true;
    }
    const bool rebuilt = ep.dirty;
    if (ep.dirty) {
        std::vector<std::string> paths;
        if (blueprint_)
            if (const blueprint::Panel* p = blueprint_->find_panel(panel_id)) paths = path_entities(*blueprint_, *p);
        apply_entity_scene(*ep.view, blueprint_scene_content(ep.scene), &ep.drawn, &paths);
        ep.dirty = false;
    }
    // The panel's annotations at the cursor, written again when they or the data box change.
    if (blueprint_)
        if (const blueprint::Panel* p = blueprint_->find_panel(panel_id)) {
            const std::vector<SceneAnnotationMark> marks = scene_annotation_marks(*p, instrument_host(&*blueprint_));
            std::string key;
            char t[160];
            for (const SceneAnnotationMark& m : marks) {
                std::snprintf(t, sizeof t, "|%d %.9g %.9g %.9g %lld %d %.9g %.9g ", int(m.kind), m.at[0], m.at[1],
                              m.at[2], (long long)m.index, m.axis, m.lo, m.hi);
                key += m.id + t + m.entity + "\x1f" + m.text;
            }
            if (rebuilt || key != ep.marks_key) {
                apply_annotation_marks(*ep.view, blueprint_scene_content(ep.scene), marks, &ep.marks_drawn);
                ep.marks_key = std::move(key);
            }
        }
    return ep.view.get();
}

namespace {

// Whether a scene panel draws a scene of its own, in a view of its own: its
// entities, or nothing but its programs when it binds no live scene
// (design/programmable-graphics.md, program-only scene panels). Two panels of one
// live scene share that scene's view, so a panel of programs alone must not.
bool own_scene(const blueprint::Panel& p) {
    if (p.primitive != blueprint::Primitive::scene) return false;
    if (!p.entities.empty()) return true;
    const auto it = p.bind.find(blueprint::kSceneSlot);
    return it == p.bind.end() || it->second.bindings.empty();
}

}  // namespace

caliper_live_views::SceneView* BlueprintRuntime::scene_view_of(const std::string& panel_id) {
    if (!blueprint_) return nullptr;
    const blueprint::Panel* p = blueprint_->find_panel(panel_id);
    if (!p || p->primitive != blueprint::Primitive::scene) return nullptr;
    if (own_scene(*p)) return entity_view(panel_id);
    auto it = p->bind.find(blueprint::kSceneSlot);
    if (it == p->bind.end() || it->second.bindings.empty()) return nullptr;
    const std::optional<std::string> name = blueprint::live_scene_name(it->second.bindings.front());
    CaliperCore* core = core_ ? core_() : nullptr;
    return name && core ? caliper_live_views::scene_view(core, name->c_str()) : nullptr;
}

bool BlueprintRuntime::scene_rect(const std::string& panel_id, float rect[4]) const {
    const auto it = scenes_->by_panel.find(panel_id);
    if (it == scenes_->by_panel.end() || !(it->second.rect[2] > 0.0f) || !(it->second.rect[3] > 0.0f)) return false;
    for (int i = 0; i < 4; ++i) rect[i] = it->second.rect[i];
    return true;
}

std::vector<caliper_live_views::DrawnLabel> BlueprintRuntime::scene_labels(const std::string& panel_id) const {
    const auto it = scenes_->by_panel.find(panel_id);
    return it == scenes_->by_panel.end() ? std::vector<caliper_live_views::DrawnLabel>{} : it->second.labels;
}

bool BlueprintRuntime::scene_gesture(const std::string& panel_id, bool* down, bool* pick_pending) const {
    const auto it = scenes_->by_panel.find(panel_id);
    if (it == scenes_->by_panel.end()) return false;
    const caliper_live_views::SceneRectState& st = it->second;
    if (down) *down = st.down;
    if (pick_pending) *pick_pending = st.click || st.entity_pending || st.frame_pending;
    return true;
}

std::string BlueprintRuntime::scene_panel_at(float x, float y) const {
    for (const auto& [id, st] : scenes_->by_panel)
        if (st.down) return id;
    for (const auto& [id, st] : scenes_->by_panel)
        if (x >= st.rect[0] && y >= st.rect[1] && x < st.rect[0] + st.rect[2] && y < st.rect[1] + st.rect[3]) return id;
    return {};
}

const BlueprintScene* BlueprintRuntime::entity_scene(const std::string& panel_id) const {
    auto it = scenes_->entities.find(panel_id);
    return it == scenes_->entities.end() ? nullptr : &it->second->scene;
}

struct BlueprintRuntime::UiPanelStates {
    struct CacheEntry {
        std::string key;
        ResolvedUiProgram resolved;
    };
    struct SceneReviewEntry {
        std::string key;
        bool needs_review = false;
        std::string target;
        std::string sha256;
        caliper_ui::UiForeignReviewInfo info;
    };
    struct KeySpaceMeta {
        std::string hover_owner_panel;
        bool hover_explicit = false;
        std::string selection_owner_panel;
        std::uint64_t hover_version = 0;
        std::uint64_t selection_version = 0;
    };
    struct KeySpaceStore {
        std::map<std::string, caliper_ui::UiKeySpaceSnapshot> snapshots;
        std::map<std::string, KeySpaceMeta> meta;
        std::map<std::string, std::string> panel_selection_space;
        std::uint64_t global_version = 0;
        std::uint64_t next_seq = 0;

        void clear() {
            snapshots.clear();
            meta.clear();
            panel_selection_space.clear();
            global_version = 0;
            next_seq = 0;
        }

        void build_read_snapshot(
            const std::string& panel_id,
            std::map<std::string, caliper_ui::UiKeySpaceSnapshot>* out_snapshots,
            std::map<std::string, caliper_ui::UiPickData>* out_prior_implicit) const {
            if (!out_snapshots || !out_prior_implicit) return;
            *out_snapshots = snapshots;
            out_prior_implicit->clear();
            for (auto& [sp, snap] : *out_snapshots) {
                if (!snap.hovered.has_value()) continue;
                const auto mit = meta.find(sp);
                if (mit != meta.end() && !mit->second.hover_explicit && mit->second.hover_owner_panel == panel_id) {
                    (*out_prior_implicit)[sp] = *snap.hovered;
                    snap.hovered.reset();
                }
            }
        }

        static bool same_pick_key_set(const caliper_ui::UiPickData& a, const caliper_ui::UiPickData& b) {
            if (a.key != b.key) return false;
            if (a.keys != b.keys) return false;
            if (a.index != b.index) return false;
            if (!a.key.has_value() && a.keys.empty() && !a.index.has_value()) {
                return a.entity == b.entity && a.row == b.row && a.column == b.column;
            }
            return true;
        }

        bool apply_pick_write(const std::string& panel_id, const caliper_ui::UiPickWrite& w,
                              std::vector<std::string>* cleared_panels = nullptr) {
            bool changed = false;
            auto record_cleared_panel = [&](const std::string& pid) {
                if (!cleared_panels || pid.empty()) return;
                if (std::find(cleared_panels->begin(), cleared_panels->end(), pid) == cleared_panels->end())
                    cleared_panels->push_back(pid);
            };
            if (w.clear) {
                if (w.space.empty()) {
                    for (const auto& [pid, sp] : panel_selection_space) {
                        (void)sp;
                        record_cleared_panel(pid);
                    }
                    panel_selection_space.clear();
                    for (auto& kv : snapshots) {
                        if (kv.second.selection.has_value() || kv.second.mask) {
                            record_cleared_panel(meta[kv.first].selection_owner_panel);
                            kv.second.selection.reset();
                            kv.second.selection_gpu = false;
                            kv.second.selection_seq = ++next_seq;
                            ++kv.second.version;
                            ++meta[kv.first].selection_version;
                            meta[kv.first].selection_owner_panel.clear();
                            changed = true;
                        }
                    }
                    if (changed) ++global_version;
                } else {
                    for (auto it = panel_selection_space.begin(); it != panel_selection_space.end();) {
                        if (it->second == w.space) {
                            record_cleared_panel(it->first);
                            it = panel_selection_space.erase(it);
                        } else {
                            ++it;
                        }
                    }
                    if (const auto sit = snapshots.find(w.space); sit != snapshots.end()) {
                        caliper_ui::UiKeySpaceSnapshot& snap = sit->second;
                        if (snap.selection.has_value() || snap.mask) {
                            record_cleared_panel(meta[w.space].selection_owner_panel);
                            snap.selection.reset();
                            snap.selection_gpu = false;
                            snap.selection_seq = ++next_seq;
                            ++snap.version;
                            ++meta[w.space].selection_version;
                            ++global_version;
                            meta[w.space].selection_owner_panel.clear();
                            changed = true;
                        }
                    }
                }
                return changed;
            }
            const std::string sp = w.space.empty() ? std::string("default") : w.space;
            caliper_ui::UiPickData pk = caliper_ui::ui_pick_data_from_json(w.fields);
            pk.space = sp;
            if (!pk.panel.has_value() || pk.panel->empty()) pk.panel = panel_id;
            caliper_ui::normalize_ui_pick_data(pk, sp);
            if (pk.key.has_value() && pk.keys.empty()) pk.keys.push_back(*pk.key);
            caliper_ui::UiKeySpaceSnapshot& snap = snapshots[sp];
            if (!snap.selection.has_value() || !same_pick_key_set(*snap.selection, pk) || snap.mask_selection_differs(pk)) {
                ++snap.version;
                ++meta[sp].selection_version;
                ++global_version;
                snap.selection_seq = ++next_seq;
                changed = true;
            }
            pk.version = snap.version;
            snap.selection = std::move(pk);
            snap.selection_gpu = w.gpu_origin;
            meta[sp].selection_owner_panel = panel_id;
            panel_selection_space[panel_id] = sp;
            return changed;
        }

        bool apply_hover_writes(const std::string& panel_id,
                                const std::vector<caliper_ui::UiHoverWrite>& writes,
                                std::size_t start_idx,
                                bool is_final_frame_flush,
                                std::vector<std::string>* cleared_owners = nullptr) {
            bool changed = false;
            auto record_cleared_owner = [&](const std::string& owner) {
                if (!cleared_owners || owner.empty()) return;
                if (std::find(cleared_owners->begin(), cleared_owners->end(), owner) == cleared_owners->end())
                    cleared_owners->push_back(owner);
            };
            // Coalesce consecutive implicit hover writes for the same space so overlapping
            // keyed marks apply only the topmost hit without spurious version bumps.
            std::vector<const caliper_ui::UiHoverWrite*> ordered;
            ordered.reserve(writes.size() > start_idx ? writes.size() - start_idx : 0);
            for (std::size_t i = start_idx; i < writes.size(); ++i) {
                const caliper_ui::UiHoverWrite& hw = writes[i];
                if (!hw.explicit_write && !hw.clear) {
                    const std::string sp = hw.space.empty() ? std::string("default") : hw.space;
                    bool replaced = false;
                    for (std::size_t j = ordered.size(); j > 0; --j) {
                        const caliper_ui::UiHoverWrite* prev = ordered[j - 1];
                        if (prev->explicit_write || prev->clear) break;
                        const std::string prev_sp = prev->space.empty() ? std::string("default") : prev->space;
                        if (prev_sp == sp) {
                            ordered[j - 1] = &hw;
                            replaced = true;
                            break;
                        }
                    }
                    if (!replaced) ordered.push_back(&hw);
                } else {
                    ordered.push_back(&hw);
                }
            }

            for (const caliper_ui::UiHoverWrite* hwp : ordered) {
                const caliper_ui::UiHoverWrite& hw = *hwp;
                if (hw.clear || !hw.pick.has_value()) {
                    if (hw.space.empty()) {
                        bool any_cleared = false;
                        for (auto& kv : snapshots) {
                            if (kv.second.hovered.has_value() ||
                                (hw.explicit_write && kv.second.mask)) {
                                record_cleared_owner(meta[kv.first].hover_owner_panel);
                                kv.second.hovered.reset();
                                kv.second.hover_seq = ++next_seq;
                                if (hw.explicit_write) kv.second.hover_gpu = false;
                                ++kv.second.version;
                                ++meta[kv.first].hover_version;
                                meta[kv.first].hover_owner_panel.clear();
                                meta[kv.first].hover_explicit = false;
                                any_cleared = true;
                            }
                        }
                        if (any_cleared) {
                            ++global_version;
                            changed = true;
                        }
                    } else if (const auto sit = snapshots.find(hw.space); sit != snapshots.end()) {
                        caliper_ui::UiKeySpaceSnapshot& snap = sit->second;
                        if (snap.hovered.has_value() ||
                            (hw.explicit_write && snap.mask)) {
                            record_cleared_owner(meta[hw.space].hover_owner_panel);
                            snap.hovered.reset();
                            snap.hover_seq = ++next_seq;
                            if (hw.explicit_write) snap.hover_gpu = false;
                            ++snap.version;
                            ++meta[hw.space].hover_version;
                            ++global_version;
                            meta[hw.space].hover_owner_panel.clear();
                            meta[hw.space].hover_explicit = false;
                            changed = true;
                        }
                    }
                    continue;
                }
                const std::string sp = hw.space.empty() ? std::string("default") : hw.space;
                caliper_ui::UiPickData pk = *hw.pick;
                pk.space = sp;
                if (!pk.panel.has_value() || pk.panel->empty()) pk.panel = panel_id;
                caliper_ui::normalize_ui_pick_data(pk, sp);
                caliper_ui::UiKeySpaceSnapshot& snap = snapshots[sp];
                if (!snap.hovered.has_value() || !same_pick_key_set(*snap.hovered, pk) ||
                    (!pk.gpu_origin && snap.mask_hover_differs(pk))) {
                    ++snap.version;
                    ++meta[sp].hover_version;
                    ++global_version;
                    snap.hover_seq = ++next_seq;
                    changed = true;
                }
                pk.version = snap.version;
                snap.hover_gpu = pk.gpu_origin;
                snap.hovered = std::move(pk);
                meta[sp].hover_owner_panel = panel_id;
                meta[sp].hover_explicit = hw.explicit_write;
            }

            if (is_final_frame_flush) {
                std::set<std::string> touched_spaces;
                for (const caliper_ui::UiHoverWrite& hw : writes) {
                    if (!hw.clear && hw.pick.has_value()) {
                        touched_spaces.insert(hw.space.empty() ? std::string("default") : hw.space);
                    }
                }
                bool any_auto_cleared = false;
                for (auto& kv : snapshots) {
                    const std::string& sp = kv.first;
                    caliper_ui::UiKeySpaceSnapshot& snap = kv.second;
                    KeySpaceMeta& m = meta[sp];
                    if (snap.hovered.has_value() && !m.hover_explicit && m.hover_owner_panel == panel_id &&
                        touched_spaces.count(sp) == 0) {
                        record_cleared_owner(m.hover_owner_panel);
                        snap.hovered.reset();
                        ++snap.version;
                        ++m.hover_version;
                        m.hover_owner_panel.clear();
                        any_auto_cleared = true;
                    }
                }
                if (any_auto_cleared) {
                    ++global_version;
                    changed = true;
                }
            }
            return changed;
        }

        // Clears implicit hovers owned by any UI panel that does not currently hold the pointer
        // (nor an active drag), returning the owning panel ids cleared so hover-leave reaches
        // every sibling panel on the exact same frame.
        std::vector<std::string> clear_stale_implicit_hovers(
            const std::function<bool(const std::string&)>& panel_can_hover) {
            std::vector<std::string> cleared_owners;
            bool any_cleared = false;
            for (auto& kv : snapshots) {
                const std::string& sp = kv.first;
                caliper_ui::UiKeySpaceSnapshot& snap = kv.second;
                KeySpaceMeta& m = meta[sp];
                if (!snap.hovered.has_value() || m.hover_explicit || m.hover_owner_panel.empty())
                    continue;
                if (panel_can_hover(m.hover_owner_panel))
                    continue;
                const std::string owner = m.hover_owner_panel;
                snap.hovered.reset();
                ++snap.version;
                ++m.hover_version;
                m.hover_owner_panel.clear();
                any_cleared = true;
                if (std::find(cleared_owners.begin(), cleared_owners.end(), owner) == cleared_owners.end()) {
                    cleared_owners.push_back(owner);
                }
            }
            if (any_cleared) ++global_version;
            return cleared_owners;
        }

        std::map<std::string, std::vector<int64_t>> linked_int_keys() const {
            std::map<std::string, std::vector<int64_t>> out;
            auto collect = [](const std::optional<caliper_ui::UiPickData>& d, std::vector<int64_t>& dst) {
                if (!d.has_value()) return;
                if (!d->keys.empty()) {
                    for (const auto& k : d->keys) {
                        if (auto iv = k.as_int(); iv.has_value()) dst.push_back(*iv);
                    }
                } else if (d->key.has_value()) {
                    if (auto iv = d->key->as_int(); iv.has_value()) dst.push_back(*iv);
                } else if (d->index.has_value()) {
                    dst.push_back(*d->index);
                }
            };
            for (const auto& kv : snapshots) {
                std::vector<int64_t> ids;
                collect(kv.second.hovered, ids);
                collect(kv.second.selection, ids);
                if (!ids.empty()) {
                    std::sort(ids.begin(), ids.end());
                    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
                    out[kv.first] = std::move(ids);
                }
            }
            return out;
        }
    };
    // isolated_host MUST be declared before scene_host so owned
    // SceneViews release their DrawFeed and Backend handles before teardown.
    std::unique_ptr<ProgramHost> isolated_host;
    std::string isolated_workspace;
    bool can_evaluate = true;
    // The run state of this frame: the words of run.state, or none when no script is attached.
    std::optional<std::string> run_state;
    bool live = false;
#ifdef __EMSCRIPTEN__
    // A scene can borrow this address from scene.begin until scene.finish on a later tick.
    struct SliceFeed final : caliper_draw::DrawFeed {
        explicit SliceFeed(caliper_draw::DrawFeed& feed) : live(feed) {}
        caliper_draw::DrawFeed& live;
        std::shared_ptr<caliper_draw::DrawFeed> pinned;

        caliper_draw::DrawFeed& current() const { return pinned ? *pinned : live; }
        std::uint64_t revision() const override { return current().revision(); }
        std::vector<caliper_draw::PanelProgram> programs() const override { return current().programs(); }
        std::vector<caliper::BoundSource> sources() const override { return current().sources(); }
        caliper_draw::DrawChecks checks() const override { return current().checks(); }
        std::shared_ptr<caliper_draw::DrawFeed> snapshot() const override {
            return pinned ? pinned : live.snapshot();
        }
        void frame(caliper_draw::DrawRuntime& runtime, caliper_draw::FrameInputs* inputs) override {
            current().frame(runtime, inputs);
        }
        void status(const caliper_draw::DrawRuntime& runtime) override {
            if (!pinned || revision() == live.revision()) live.status(runtime);
        }
    };

    struct SliceFeeds {
        bool pinned = false;
        std::map<std::string, std::unique_ptr<SliceFeed>> feeds;
        std::map<std::string, std::vector<caliper::BoundSource>> borrowed_sources;

        SliceFeed* feed(const std::string& id, caliper_draw::DrawHost& host) {
            auto& view = feeds[id];
            if (!view) {
                view = std::make_unique<SliceFeed>(*host.feed(id));
                if (pinned) view->pinned = std::make_shared<caliper_draw::RetainedDrawFeed>();
            }
            return view.get();
        }

        void pin(const blueprint::Blueprint& shown, caliper_draw::DrawHost& host,
                 BlueprintPanelSource* source) {
            if (pinned) return;
            for (const auto& panel : shown.panels) {
                if (panel.primitive != blueprint::Primitive::scene) continue;
                feed(panel.id, host);
                if (source) borrowed_sources.emplace(panel.id, source->resolve(shown, panel.id).sources);
            }
            for (auto& entry : feeds) entry.second->pinned = entry.second->live.snapshot();
            pinned = true;
        }

        void unpin() {
            if (!pinned) return;
            for (auto& entry : feeds) entry.second->pinned.reset();
            borrowed_sources.clear();
            pinned = false;
        }
    };
    caliper_live_views::UiSceneHost::PanelSceneResolver resolve_borrowed_scene;
    std::map<std::string, SliceFeeds> slice_feeds;
#endif
    caliper_live_views::UiSceneHost scene_host;
    std::map<std::string, std::unique_ptr<caliper_live_views::UiSceneHost>> piece_scenes;
    std::map<std::string, std::unique_ptr<caliper_ui::UiPanelHost>> hosts;
    std::map<std::string, caliper_ui::UiPanelDrawOutput> outputs;
    std::map<std::string, CacheEntry> cache;
    std::map<std::string, SceneReviewEntry> scene_review_cache;
    std::map<std::string, nlohmann::json> last_hovered;
    KeySpaceStore key_spaces;
    std::map<std::string, ImRect> foreign_approve_rects;
    std::vector<caliper_ui::UiStateWrite> pending_writes;
    std::vector<UiPanelPickWrite> pending_picks;
    std::vector<caliper_ui::UiCursorWrite> pending_cursor_writes;
    std::vector<UiPanelCommand> pending_commands;
#ifndef __EMSCRIPTEN__
    std::optional<stroke::Controller> stroke;
    bool checked_stroke = false;
    std::string stroke_attachment;
#endif
    std::vector<ForeignPieceApproval> pending_foreign_approvals;
    using CommandRefusal = std::pair<std::string, caliper_builder::Error>;
    std::map<std::string, CommandRefusal> command_refusals;  // by panel id (note_command_result)
    std::map<std::string, std::string> drawn_notices;    // by panel id, as the last draw showed them
    std::string command_notice_run;                      // the run they were refused in
    std::string last_interacted_ui_panel;
    bool last_interacted_control = false;
    DrawLinkEvents last_draw_links;
    struct AudioTrackIdentity {
        std::string panel_id;
        std::string slot;
        std::string source_id;
        std::optional<std::int64_t> step;
        const void* data_owner = nullptr;
        const std::uint8_t* data_ptr = nullptr;
        std::uint64_t nbytes = 0;
        std::uint32_t sample_rate = 0;
        bool operator==(const AudioTrackIdentity& o) const {
            return panel_id == o.panel_id && slot == o.slot && source_id == o.source_id && step == o.step &&
                   data_owner == o.data_owner && data_ptr == o.data_ptr && nbytes == o.nbytes &&
                   sample_rate == o.sample_rate;
        }
        bool operator!=(const AudioTrackIdentity& o) const { return !(*this == o); }
    };
    struct AudioSyncState {
        std::optional<AudioTrackIdentity> loaded;
        std::optional<std::int64_t> cursor_step;
        void reset() {
            loaded.reset();
            cursor_step.reset();
        }
    };
    static AudioTrackIdentity make_audio_track_identity(const std::string& panel_id,
                                                        const std::string& slot,
                                                        const PreparedUiRawSource& rs) {
        AudioTrackIdentity id;
        id.panel_id = panel_id;
        id.slot = slot;
        id.source_id = rs.source_id;
        id.step = rs.step;
        id.data_owner = rs.tensor.storage_owner().get();
        id.data_ptr = rs.tensor.data();
        id.nbytes = rs.tensor.nbytes();
        id.sample_rate = rs.tensor.sample_rate_hz();
        return id;
    }
    AudioSyncState audio_sync;
    std::uint64_t frame_counter = 0;
    std::uint64_t blueprint_gen = 0;

    ProgramHost& active_program_host() {
        return isolated_host ? *isolated_host : program_host();
    }
    std::string active_workspace() const {
        return !isolated_workspace.empty() ? isolated_workspace : current_program_workspace();
    }
    // The workspace pieces of `workspace`, kept while the workspace stays the same, so that a frame
    // does not make a source for each pin it resolves.
    const caliper_builder::WorkspacePieces* snapshot_pieces = nullptr;
    std::string pieces_workspace;
    std::unique_ptr<caliper_builder::WorkspacePieces> pieces;
    const caliper_builder::WorkspacePieces& workspace_pieces_for(const std::string& workspace) {
        if (snapshot_pieces) return *snapshot_pieces;
        if (!pieces || pieces_workspace != workspace) {
            pieces = workspace_pieces(workspace);
            pieces_workspace = workspace;
        }
        return *pieces;
    }

    caliper_live_views::UiSceneHost& provider(const std::string& panel) {
        if (!live) return scene_host;
        auto& scene = piece_scenes[panel];
        if (!scene) {
            scene = scene_host.make_piece_host();
#ifdef __EMSCRIPTEN__
            auto& feeds = slice_feeds[panel];
            scene->set_draw_feed_resolver([this, &feeds](const std::string& id) {
                return feeds.feed(id, active_program_host().host);
            });
            scene->set_panel_scene_resolver([this, &feeds](const std::string& id) {
                auto borrowed = resolve_borrowed_scene(id);
                borrowed.feed = feeds.feed(id, active_program_host().host);
                if (feeds.pinned) {
                    const auto it = feeds.borrowed_sources.find(id);
                    borrowed.sources = it == feeds.borrowed_sources.end()
                        ? std::vector<caliper::BoundSource>{} : it->second;
                }
                return borrowed;
            });
#endif
        }
        return *scene;
    }

#ifndef __EMSCRIPTEN__
    const stroke::Controller* combined_stroke() const {
        return stroke && stroke->bindings.combined ? &*stroke : nullptr;
    }
#endif

    std::optional<CommandRefusal> command_refusal(const std::string& panel) const {
        const auto saved = command_refusals.find(panel);
#ifndef __EMSCRIPTEN__
        if (const auto* pen = combined_stroke(); pen && panel == pen->bindings.pad) {
            // The watch owns run.eval until a new edit or route recovery clears its problem.
            if (!pen->problem().empty())
                return CommandRefusal{"run.eval", {caliper_codes::kProgramResourcesUnavailable, pen->problem(), panel}};
            if (saved != command_refusals.end() && saved->second.first == "run.eval") return std::nullopt;
        }
#endif
        if (saved == command_refusals.end()) return std::nullopt;
        return saved->second;
    }

    void retire_live() {
        if (!live) return;
#ifndef __EMSCRIPTEN__
        if (stroke) {
            command_refusals.erase(stroke->bindings.pad);
            command_refusals.erase(stroke->bindings.evidence);
        }
        stroke.reset();
        checked_stroke = false;
#endif
        // Revoke renderer loans before any source, evaluator or view goes away.
        hosts.clear();
        piece_scenes.clear();
#ifdef __EMSCRIPTEN__
        slice_feeds.clear();
#endif
        outputs.clear();
        last_hovered.clear();
        key_spaces.clear_stale_implicit_hovers([](const auto&) { return false; });
        last_interacted_ui_panel.clear();
        last_interacted_control = false;
    }

    ~UiPanelStates() {
        retire_live();
        scene_host.reset();
        isolated_host.reset();
    }
};

BlueprintRuntime::BlueprintRuntime(BlueprintTextures& textures, bool live_pieces)
    : textures_(textures), scenes_(std::make_unique<SceneStates>()), ui_states_(std::make_unique<UiPanelStates>()) {
    scenes_->fallback_opener = component_backend_opener();
    ui_states_->live = live_pieces;
    ui_states_->scene_host.set_backend_opener(
        [this](caliper_gfx::Backend** out_gfx, const caliper_gfx::ProgramDesc** out_programs) -> bool {
            std::string why;
            return shared_scene_layer(out_gfx, out_programs, &why);
        });
    ui_states_->scene_host.set_draw_feed_resolver([this](const std::string& panel_id) {
        return ui_states_->active_program_host().host.feed(panel_id);
    });
    auto resolve_borrowed_scene =
        [this](const std::string& scene_panel_id) -> caliper_live_views::UiSceneHost::BorrowedScene {
            auto* view = scene_view_of(scene_panel_id);
            const auto& shown = blueprint_preview_ ? *blueprint_preview_ : *blueprint_;
            const auto data = source_ ? source_->resolve(shown, scene_panel_id) : caliper_builder::PanelData{};
            return {view, ui_states_->active_program_host().host.feed(scene_panel_id), data.sources};
        };
#ifdef __EMSCRIPTEN__
    ui_states_->resolve_borrowed_scene = resolve_borrowed_scene;
#endif
    ui_states_->scene_host.set_panel_scene_resolver(std::move(resolve_borrowed_scene));
    ui_states_->scene_host.set_live_scene_resolver(
        [this](const std::string& live_name) -> caliper_live_views::SceneView* {
            CaliperCore* core = core_ ? core_() : nullptr;
            return core ? caliper_live_views::scene_view(core, live_name.c_str()) : nullptr;
        });
    ui_states_->scene_host.set_before_draw_hook([this]() {
        give_program_cursor(ui_states_->active_program_host(), history_);
    });
}

void BlueprintRuntime::set_model_evaluation_available(bool available) {
    ui_states_->can_evaluate = available;
}

std::vector<caliper_builder::ProgramStatus> BlueprintRuntime::draw_program_status() const {
    return drawn_items(ui_states_->active_program_host().host);
}

void BlueprintRuntime::set_isolated(std::string workspace, bool can_evaluate,
                                    const caliper_builder::WorkspacePieces* snapshot_pieces) {
    if (!ui_states_) return;
    if (!ui_states_->isolated_host) {
        if (program_host().state_owner == this) {
            program_host().host.set_evaluate(nullptr);
            program_host().host.set_resources(nullptr);
            program_host().state_owner = nullptr;
        }
        if (program_host().events_owner == this) {
            program_host().host.set_events(nullptr);
            program_host().events_owner = nullptr;
        }
    }
    ui_states_->retire_live();
    ui_states_->scene_host.reset();
    ui_states_->isolated_workspace = std::move(workspace);
    set_model_evaluation_available(can_evaluate);
    ui_states_->isolated_host = std::make_unique<ProgramHost>();
    std::string ws = ui_states_->isolated_workspace;
    ui_states_->isolated_host->workspace = [ws]() {
        return !ws.empty() ? ws : current_program_workspace();
    };
    ui_states_->snapshot_pieces = snapshot_pieces;
    init_program_host_resolver(ui_states_->isolated_host.get(), snapshot_pieces);
    if (values_ || history_) set_instrument_state(values_, history_);
    if (events_) ui_states_->isolated_host->host.set_events(events_);
    if (blueprint_) ui_states_->isolated_host->host.reconcile(*blueprint_);
}

bool BlueprintRuntime::has_pending_scene_pick() const {
    if (ui_states_ && ui_states_->scene_host.has_pending_click_pick()) return true;
    if (ui_states_)
        for (const auto& [id, scene] : ui_states_->piece_scenes)
            if (scene->has_pending_click_pick()) return true;
    if (scenes_) {
        for (const auto& [pid, st] : scenes_->by_panel) {
            (void)pid;
            if (st.click || st.entity_pending || st.frame_pending) return true;
        }
    }
    return false;
}

const BlueprintRuntime::DrawLinkEvents& BlueprintRuntime::last_draw_links() const {
    static const DrawLinkEvents kEmpty;
    return ui_states_ ? ui_states_->last_draw_links : kEmpty;
}

std::map<std::string, std::uint64_t> BlueprintRuntime::key_space_versions() const {
    std::map<std::string, std::uint64_t> out;
    if (!ui_states_) return out;
    for (const auto& kv : ui_states_->key_spaces.snapshots) {
        out[kv.first] = kv.second.version;
    }
    return out;
}

std::map<std::string, BlueprintRuntime::KeySpaceVersions> BlueprintRuntime::key_space_channel_versions() const {
    std::map<std::string, KeySpaceVersions> out;
    if (!ui_states_) return out;
    for (const auto& kv : ui_states_->key_spaces.snapshots) {
        KeySpaceVersions v;
        v.version = kv.second.version;
        if (const auto mit = ui_states_->key_spaces.meta.find(kv.first);
            mit != ui_states_->key_spaces.meta.end()) {
            v.hover_version = mit->second.hover_version;
            v.selection_version = mit->second.selection_version;
        }
        out[kv.first] = v;
    }
#if defined(CALIPER_HAVE_DRAW)
    if (const auto* masks = ui_states_->scene_host.key_masks())
        for (const auto& [name, mask] : masks->spaces()) {
            auto& value = out[name];
            value.version += mask.version;
            value.hover_version += mask.hover_version;
            value.selection_version += mask.selection_version;
        }
#endif
    return out;
}

std::uint64_t BlueprintRuntime::picks_version() const {
    return ui_states_ ? ui_states_->key_spaces.global_version : 0;
}

std::map<std::string, BlueprintRuntime::PickMaskStatus> BlueprintRuntime::pick_mask_status(std::string_view panel_id) const {
    std::map<std::string, PickMaskStatus> out;
#if defined(CALIPER_HAVE_DRAW)
    if (!ui_states_) return out;
    const auto* host = &ui_states_->scene_host;
    if (ui_states_->live && !panel_id.empty()) {
        const auto piece = ui_states_->piece_scenes.find(std::string(panel_id));
        if (piece == ui_states_->piece_scenes.end()) return out;
        host = piece->second.get();
    }
    if (const auto* masks = host->key_masks())
        for (const auto& [name, mask] : masks->published_spaces())
            out[name] = {mask.version, mask.snapshot->version, mask.snapshot->count,
                         mask.convergence_frames, mask.readback_us, mask.region_gpu_ms, mask.selection_version};
#else
    (void)panel_id;
#endif
    return out;
}

void BlueprintRuntime::set_scene_layer(SceneLayer layer) {
    if (ui_states_) {
        ui_states_->retire_live();
        ui_states_->scene_host.reset();
        ui_states_->scene_host.set_backend(nullptr, nullptr);
    }
    scenes_->entities.clear();
    scenes_->gfx.reset();
    scenes_->backend = nullptr;
    scenes_->programs = nullptr;
    scene_layer_ = std::move(layer);
}

caliper_live_views::SceneView* BlueprintRuntime::ui_viewport_scene(
    const std::string& panel_id,
    const std::string& viewport_id) const {
    if (!ui_states_) return nullptr;
    const auto it = ui_states_->piece_scenes.find(panel_id);
    const auto& scene = it == ui_states_->piece_scenes.end() ? ui_states_->scene_host : *it->second;
    return scene.viewport_scene(panel_id, viewport_id);
}

bool BlueprintRuntime::camera_area(const std::string& panel_id, float x, float y) const {
    auto inside = [x, y](const float r[4]) {
        return r[2] > 0.0f && r[3] > 0.0f && x >= r[0] && y >= r[1] && x < r[0] + r[2] && y < r[1] + r[3];
    };
    float r[4];
    if (scene_rect(panel_id, r) && inside(r)) return true;
    const auto it = entries_.find(panel_id);
    return it != entries_.end() && it->second.view.data.primitive == blueprint::Primitive::points &&
           it->second.view.data.points.three_d && inside(it->second.view.points_view.rect.data());
}

bool BlueprintRuntime::points_turn(const std::string& panel_id, double q[4]) const {
    const auto it = entries_.find(panel_id);
    if (it == entries_.end() || it->second.view.data.primitive != blueprint::Primitive::points ||
        !it->second.view.data.points.three_d || it->second.view.points_view.id.empty())
        return false;
    std::copy(it->second.view.points_view.rotation.begin(), it->second.view.points_view.rotation.end(), q);
    return true;
}

void BlueprintRuntime::set_instruments(caliper_builder::EventSink* events, caliper_builder::RunControl* run) {
    events_ = events;
    run_ = run;
    ProgramHost& ph = ui_states_->active_program_host();
    if (events) ph.host.set_events(events);       // the programs' draw events
    if (events && !ui_states_->isolated_host) ph.events_owner = this;
}

void BlueprintRuntime::set_instrument_state(caliper_builder::ValueStore* values, caliper_builder::StepHistorySource* history) {
    values_ = values;
    if (history_ != history) {
        bound_evaluations_.values.clear();
#ifndef __EMSCRIPTEN__
        if (ui_states_->stroke) ui_states_->retire_live();
#endif
    }
    history_ = history;
    ProgramHost& ph = ui_states_->active_program_host();
    if ((values || history) && !ui_states_->isolated_host) ph.state_owner = this;
    // The programs' params follow their references, and their resources come from the history.
    caliper_draw::DrawHost& programs = ph.host;
    programs.set_evaluate(draw_param_values(values, history));
    programs.set_resources(
        history ? caliper_draw::DrawHost::Resources(
                      [history, held = std::make_shared<std::shared_ptr<const std::vector<std::uint8_t>>>()](
                          const std::string& program, const std::string& resource, std::int64_t cursor,
                          caliper_draw::ResourceVersion* out, std::uint64_t* epoch) {
                          const std::optional<caliper_builder::ResourceVersion> v =
                              history->resource_at(program + "/" + resource, cursor);
                          if (!v || !v->bytes || !out) return false;
                          *held = v->bytes;   // the bytes stay valid until the next call
                          out->resource = resource;
                          out->step = v->step;
                          out->serial = v->serial;   // a version that replaced another at its step
                          out->count = v->count;   // a texture's and a narrow buffer's words
                          out->width = v->width;
                          out->height = v->height;
                          out->format = v->format;
                          out->elements = v->elements;
                          out->owner = *held;
                          out->bytes = (*held)->data();
                          out->size = (*held)->size();
                          if (epoch) *epoch = 0;
                          return true;
                      })
                : nullptr);
    programs.set_resource_history(draw_resource_history(history));
}

caliper_builder::ChainContext BlueprintRuntime::chain_context() const {
    caliper_builder::ChainContext c{values_, history_, 0, true};
    if (history_) {
        const caliper_builder::CursorState cursor = history_->cursor();
        c.cursor_step = cursor.step;
        c.cursor_live = cursor.live;
    }
    return c;
}

BlueprintLiveHost BlueprintRuntime::instrument_host(const blueprint::Blueprint* shown) const {
    if (frame_instruments_) {
        BlueprintLiveHost h = *frame_instruments_;
        if (shown != h.blueprint) h.bound_evaluations = nullptr;
        h.blueprint = shown;
        return h;
    }
    BlueprintLiveHost h;
    h.events = events_;
    h.run = run_;
    h.values = values_;
    h.history = history_;
    h.blueprint = shown;
    const bool held = source_ && source_->frame_held();
    h.sources = source_ ? source_->frame_sources() : nullptr;
    h.hold_evaluations = held && !h.sources;
    if ((h.sources || h.hold_evaluations) && !blueprint_preview_ && blueprint_ && shown == &*blueprint_ &&
        scope_ && *scope_ == current_scope())
        h.bound_evaluations = &bound_evaluations_;
    return h;
}

bool BlueprintRuntime::pick_scene(const std::string& panel_id, float u, float v) {
    if (!blueprint_) return false;
    const blueprint::Panel* p = blueprint_->find_panel(panel_id);
    if (!p || p->primitive != blueprint::Primitive::scene) return false;
    caliper_live_views::pick_scene_rect(scenes_->by_panel[panel_id], u, v);
    return true;
}

void BlueprintRuntime::bind_scene(Entry& e) {
    if (e.panel.primitive != blueprint::Primitive::scene) {
        e.view.scene = nullptr;
        return;
    }
    if (own_scene(e.panel)) {
        bind_entity_scene(e);
        return;
    }
    // The entry moves between maps when the blueprint changes, so the call keeps
    // copies of what it draws; a change of the panel prepares it again.
    const std::string panel = e.panel.id;
    const std::string scene = e.view.data.scene;
    caliper_live_views::SceneRectOptions o;
    const blueprint::SceneOptions& so = e.view.data.scene_options;
    o.up = so.up.value_or("");
    o.labels = so.labels.value_or(true);
    o.scale_bar = so.scale_bar.value_or(false);
    // The panel's starting camera and its axes mark. The option box keeps to the entities of a
    // blueprint, because a live scene keeps its own units (design/instruments.md).
    if (!so.view_camera.is_null()) {
        blueprint::Panel shown = e.panel;
        shown.options.scene = so;
        o.view_camera = blueprint_starting_camera(shown);
        o.view_camera_key = so.view_camera.dump();
    }
    o.axes = so.axes.value_or(true);
    o.include = so.include;
    o.exclude = so.exclude;
    o.draw_feed = ui_states_->active_program_host().host.feed(panel);
    e.view.scene = [this, panel, scene, o](const ImRect& content) {
        CaliperCore* core = core_ ? core_() : nullptr;
        if (!core || scene.empty()) {
            caliper::SourceGate gate;
            gate.total = 1;
            gate.missing = scene.empty() ? panel : scene;
            gate.unavailable = true;
            caliper_ui::draw_ui_loading_state(content.Min, content.Max, gate, caliper_ui::sternbild_ui_look());
            return true;
        }
        ProgramHost& ph = ui_states_->active_program_host();
        give_program_cursor(ph, history_);
        sync_program_pick(ph, panel, values_);
        const std::string id = "##blueprint.scene." + panel;
        auto& panel_state = scenes_->by_panel[panel];
        if (o.draw_feed) {
            const auto gate = caliper::source_gate(o.draw_feed->sources());
            const auto* scene_view = caliper_live_views::scene_view(core, scene.c_str());
            const bool has_frame = scene_view && panel_state.view == scene_view->serial() && scene_view->has_target();
            if (!gate.complete() && (gate.unavailable || !has_frame)) {
                caliper_ui::draw_ui_loading_state(content.Min, content.Max, gate, caliper_ui::sternbild_ui_look());
                return true;
            }
        }
        caliper_live_views::SceneRectOptions so = o;
        auto sink = [this, &panel, &scene](const char* type, const std::string& detail) {
            caliper_builder::Event ev;
            if (!events_ || !blueprint_scene_event(type, panel, scene, detail, &ev)) return;
            const bool pick = ev.kind == caliper_builder::EventKind::pick;
            caliper_builder::Event kept = pick ? ev : caliper_builder::Event{};
            note_program_pick(ui_states_->active_program_host(), panel, ev);
            events_->push(std::move(ev));
            if (pick) {   // the panel's last pick and its `select` write (blueprint_live_host.h)
                BlueprintLiveHost host = instrument_host(blueprint_ ? &*blueprint_ : nullptr);
                record_blueprint_pick(panel, kept, host);
            }
        };
        return caliper_live_views::draw_scene_in_rect(core, scene, id.c_str(), content.Min, content.GetSize(), so,
                                                      panel_state, sink) == caliper_live_views::SceneRectResult::drawn;
    };
}

void BlueprintRuntime::bind_entity_scene(Entry& e) {
    const std::string panel = e.panel.id;
    caliper_live_views::SceneRectOptions o;
    o.labels = e.panel.options.scene.labels.value_or(true);
    o.scale_bar = e.panel.options.scene.scale_bar.value_or(false);
    o.draw_feed = ui_states_->active_program_host().host.feed(panel);
    e.view.scene = [this, panel, o](const ImRect& content) {
        ProgramHost& ph = ui_states_->active_program_host();
        give_program_cursor(ph, history_);
        sync_program_pick(ph, panel, values_);
        caliper_live_views::SceneView* view = entity_view(panel);
        EntityPanel& ep = scenes_->entity(panel);
        if (!view) return false;   // no backend here: the panel shows its source as offline
        view->set_all_linked(ui_states_->key_spaces.linked_int_keys());
        if (auto* masks = ui_states_->scene_host.ensure_key_masks()) {
            std::map<std::pair<std::string, int>, caliper_live_views::SceneView::PickBinding> bindings;
            for (const EntityDraw& draw : blueprint_scene_content(ep.scene).draws) {
                if (draw.key_space.empty()) continue;
                for (const auto primitive : {caliper_scene::Primitive::Points, caliper_scene::Primitive::Lines})
                    bindings[{draw.path, int(primitive)}].space = draw.key_space;
            }
            view->set_key_masks(masks);
            view->set_pick_bindings(std::move(bindings), "", sternbild::col::focus, sternbild::col::bronze);
        }
        if (o.draw_feed) {
            const auto gate = caliper::source_gate(o.draw_feed->sources());
            if (!gate.complete() && (gate.unavailable || !view->has_target())) {
                caliper_ui::draw_ui_loading_state(content.Min, content.Max, gate, caliper_ui::sternbild_ui_look());
                return true;
            }
        }
        caliper_live_views::SceneRectOptions so = o;
        const std::string id = "##blueprint.entities." + panel;
        auto sink = [this, &panel, &ep](const char* type, const std::string& detail) {
            caliper_builder::Event ev;
            if (!blueprint_scene_event(type, panel, "", detail, &ev)) return;
            const bool pick = ev.kind == caliper_builder::EventKind::pick;
            const bool cleared = ev.kind == caliper_builder::EventKind::select &&
                                 ev.fields.value("entities", nlohmann::json::array()).empty();
            std::string hit_space;
            if (pick && ev.fields.contains("entity") && ev.fields["entity"].is_string() &&
                ev.fields.contains("index") && ev.fields["index"].is_number_integer()) {
                const std::string epath = ev.fields["entity"].get<std::string>();
                const std::uint64_t idx = ev.fields["index"].get<std::uint64_t>();
                if (auto f = ep.scene.pick_fields(epath, idx))
                    ev.fields["fields"] = caliper_builder::pick_fields_json(*f);
                for (const EntityDraw& d : blueprint_scene_content(ep.scene).draws) {
                    if (d.path == epath || d.entity == epath) {
                        hit_space = d.key_space;
                        break;
                    }
                }
                if (!hit_space.empty()) {
                    caliper_ui::UiPickData pk;
                    pk.entity = epath;
                    pk.panel = panel;
                    pk.space = hit_space;
                    pk.key = caliper_ui::UiPickKey::from_int(static_cast<std::int64_t>(idx));
                    pk.keys = {*pk.key};
                    pk.index = static_cast<std::int64_t>(idx);
                    pk.row = static_cast<std::int64_t>(idx);
                    caliper_ui::UiPickWrite pw;
                    pw.clear = false;
                    pw.space = hit_space;
                    pw.fields = caliper_ui::ui_pick_data_to_json(pk);
                    ui_states_->key_spaces.apply_pick_write(panel, pw);
                }
            } else if (cleared) {
                for (const EntityDraw& d : blueprint_scene_content(ep.scene).draws) {
                    if (!d.key_space.empty()) {
                        caliper_ui::UiPickWrite pw;
                        pw.clear = true;
                        pw.space = d.key_space;
                        ui_states_->key_spaces.apply_pick_write(panel, pw);
                    }
                }
            }
            if (!events_) return;
            caliper_builder::Event kept = pick ? ev : caliper_builder::Event{};
            note_program_pick(ui_states_->active_program_host(), panel, ev);
            events_->push(std::move(ev));
            if (pick) {
                BlueprintLiveHost host = instrument_host(blueprint_ ? &*blueprint_ : nullptr);
                record_blueprint_pick(panel, kept, host);
            }
        };
        const float scale = ImGui::GetIO().DisplayFramebufferScale.x > 0 ? ImGui::GetIO().DisplayFramebufferScale.x : 1.0f;
        const auto r = caliper_live_views::draw_scene_view_in_rect(*view, scale, id.c_str(), content.Min,
                                                                   content.GetSize(), so, scenes_->by_panel[panel], sink);
        // An entity that draws nothing says why, over the picture: its path and its code.
        for (const EntityDraw& d : blueprint_scene_content(ep.scene).draws)
            if (d.error && d.error.code != caliper_codes::kEntityNoData) {
                const char* label = d.error.code == caliper_codes::kEntityLimit ? "Over limit" : "Wrong shape";
                ImGui::GetWindowDrawList()->AddText(ImVec2(content.Min.x + 8, content.Max.y - 22), sternbild::col::error_text,
                                                    (std::string(label) + " " + d.entity + " (" + d.error.code + ")").c_str());
                break;
            }
        return r != caliper_live_views::SceneRectResult::missing;
    };
}

bool BlueprintRuntime::draw_control(const blueprint::Control& control, const ImRect& r, const BlueprintLook& L) {
    bool changed = false;
    // Each control in its own child window, as a panel: its own ids and clipping.
    ImGui::SetCursorScreenPos(r.Min);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 0));
    const std::string child = "##blueprint.control." + control.id;
    if (ImGui::BeginChild(child.c_str(), r.GetSize(), ImGuiChildFlags_None,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                              ImGuiWindowFlags_NoBackground)) {
        ImGui::PopStyleVar(2);
        ImGui::GetWindowDrawList()->AddRectFilled(r.Min, r.Max, L.ground);
        BlueprintLiveHost host = instrument_host(blueprint_ ? &*blueprint_ : nullptr);
        changed = draw_blueprint_control(control, r, L, host);
        // An item at the corner, so the child's bounds come from an item.
        ImGui::SetCursorScreenPos(r.Min);
        ImGui::Dummy(ImVec2(0.0f, 0.0f));
    } else {
        ImGui::PopStyleVar(2);
    }
    ImGui::EndChild();
    if (ui_states_) {
        ui_states_->last_draw_links.control_rects[control.id] = r;
        if (changed) ui_states_->last_draw_links.control_writers.push_back(control.id);
    }
    return changed;
}

BlueprintRuntime::~BlueprintRuntime() {
    // Destroy UI scene views before scenes_ and external backend teardown.
    if (ui_states_) {
        ui_states_->retire_live();
        ui_states_->scene_host.reset();
    }
    // The hosts of the process outlive this runtime: they stop reading its sink, values and history.
    if (!ui_states_ || !ui_states_->isolated_host) {
        if (program_host().state_owner == this) {
            set_instrument_state(nullptr, nullptr);
            program_host().state_owner = nullptr;
        }
        if (program_host().events_owner == this) {
            program_host().host.set_events(nullptr);
            program_host().events_owner = nullptr;
        }
    }
    for (auto& e : entries_) textures_.release(e.second.view.texture);
    for (auto& e : previews_) textures_.release(e.second.view.texture);
    for (auto& e : blueprint_preview_entries_) textures_.release(e.second.view.texture);
}

void BlueprintRuntime::set_blueprint(const blueprint::Blueprint& s) {
    const bool owner_changed = blueprint_ && blueprint_->evaluation_owner != s.evaluation_owner;
    if (blueprint_ && !owner_changed) {
        // The layout lock only controls editing. Apply it before comparing the
        // rest of the blueprint so a toggle keeps the live hosts and frames.
        if (ui_states_->live && !blueprint_preview_ && previews_.empty())
            blueprint_->instrument.layout_locked = s.instrument.layout_locked;
        if (*blueprint_ == s) return;
    }
    bound_evaluations_.values.clear();
    ui_states_->retire_live();
    ui_states_->active_program_host().host.reconcile(s);   // the programs of its scene panels
    // A panel whose fragment or sources changed is resolved again; sources
    // are shared, so any change of a source marks every panel.
    const bool sources_changed = !blueprint_ || owner_changed || blueprint_->sources != s.sources;
    blueprint_ = s;
    key_.reset(s);
    std::map<std::string, Entry> kept;
    for (const auto& p : s.panels) {
        auto it = entries_.find(p.id);
        if (it != entries_.end()) {
            Entry e = std::move(it->second);
            entries_.erase(it);
            if (sources_changed || e.panel != p) e.stale = true;
            e.panel = p;
            kept.emplace(p.id, std::move(e));
        } else {
            Entry e;
            e.panel = p;
            kept.emplace(p.id, std::move(e));
        }
    }
    for (auto& gone : entries_) textures_.release(gone.second.view.texture);
    entries_ = std::move(kept);
    ++ui_states_->blueprint_gen;
    ui_states_->scene_review_cache.clear();
    for (auto it = ui_states_->hosts.begin(); it != ui_states_->hosts.end();) {
        const blueprint::Panel* p = blueprint_->find_panel(it->first);
        if (!p || p->primitive != blueprint::Primitive::ui) {
            ui_states_->outputs.erase(it->first);
            ui_states_->cache.erase(it->first);
            it = ui_states_->hosts.erase(it);
        } else {
            ++it;
        }
    }
}

void BlueprintRuntime::clear_blueprint() {
    shutdown_audio();
    ui_states_->retire_live();
    for (auto& e : entries_) textures_.release(e.second.view.texture);
    entries_.clear();
    ui_states_->scene_host.reset();
    scenes_->by_panel.clear();
    scenes_->entities.clear();
    ui_states_->hosts.clear();
    ui_states_->outputs.clear();
    ui_states_->cache.clear();
    ui_states_->scene_review_cache.clear();
    ui_states_->last_hovered.clear();
    ui_states_->key_spaces.clear();
    ui_states_->foreign_approve_rects.clear();
    ui_states_->pending_writes.clear();
    ui_states_->pending_picks.clear();
    ui_states_->pending_cursor_writes.clear();
    ui_states_->pending_commands.clear();
    ui_states_->pending_foreign_approvals.clear();
    ui_states_->command_refusals.clear();
    ui_states_->drawn_notices.clear();
    ++ui_states_->blueprint_gen;
    blueprint_.reset();
    layout_ = {};
    // Another instrument is a new scope: its panels start from Loading and the page covers again.
    ++instrument_;
}

void BlueprintRuntime::set_source(BlueprintPanelSource* source) {
    if (source_ != source) bound_evaluations_.values.clear();
    source_ = source;
    invalidate();
}

void BlueprintRuntime::invalidate() {
    for (auto& e : entries_) e.second.stale = true;
    ++ui_states_->blueprint_gen;
}

namespace {

bool out_of_range(const caliper_builder::Error& e) { return e && e.code == caliper_codes::kResolveOutOfRange; }

}  // namespace

void BlueprintRuntime::prepare(Entry& e, const PanelData& resolved, const blueprint::Blueprint* blueprint) {
    // A busy loader: a panel whose scope has a settled frame keeps it while newer data is pending
    // (transition 3), and resolves again when the loader is done (the source's revision grows then).
    // Without a settled frame the panel shows its loading surface (transition 1). A new scope has no
    // settled frame, so a reset always wins over a busy loader.
    if (resolved.error.code == caliper_codes::kResolveBusy && panel_phase(e.panel.id) != BlueprintPanelPhase::loading) {
        e.view.held_sources = true;
        e.stale = false;
        return;
    }
    e.view.source_gate = caliper::source_gate(resolved.sources);
    e.view.held_sources = false;
    if (e.panel.primitive != blueprint::Primitive::ui && !e.view.source_gate.complete() && e.last_good) {
        e.view.held_sources = !e.view.source_gate.unavailable;
        e.generation = resolved.generation;
        e.stale = false;
        return;
    }
    textures_.release(e.view.texture);
    e.view.texture = nullptr;
    e.view.packed_points.reset();
    e.view.packed_points_version = 0;
    e.view.table_rows_json.reset();
    e.view.table_rows_version = 0;
    // A reference whose value is outside the range of its place stops its
    // chain (resolve.out_of_range). The panel, or each entity that the error
    // stopped, then keeps the last good data, and the header shows the error.
    PanelData data = resolved;
    std::optional<caliper_builder::Error> held;
    if (out_of_range(data.error)) {
        held = data.error;
        if (e.last_good) {
            data = *e.last_good;
            data.generation = resolved.generation;
        }
    } else if (!data.error) {
        for (caliper_builder::EntityData& ent : data.entities) {
            if (!out_of_range(ent.error)) continue;
            if (!held) held = ent.error;
            if (!e.last_good) continue;
            for (const caliper_builder::EntityData& old : e.last_good->entities)
                if (old.path == ent.path && !old.error) {
                    ent = old;
                    break;
                }
        }
    }
    if (!data.error && e.view.source_gate.complete()) e.last_good = data;
    // The panel as it draws now: its option references applied.
    const caliper_builder::ChainContext chain = chain_context();
    const blueprint::Panel shown = caliper_builder::panel_with_values(e.panel, &chain);
    e.view.data = prepare_panel(blueprint ? *blueprint : blueprint_ ? *blueprint_ : blueprint::Blueprint{}, shown, data, limits_);
    if (held && e.view.data.state.ready())
        e.view.data.notice = panel_state_for_error(held->code, held->where.empty() ? held->code : held->where);
    e.view.fit_frames = 2;
    ++e.view.version;
    e.stale = false;
    e.generation = data.generation;
    if (own_scene(e.panel)) {
        EntityPanel& ep = scenes_->entity(e.panel.id);
        const blueprint::Blueprint* bp_ptr = blueprint ? blueprint : (blueprint_ ? &*blueprint_ : nullptr);
        ep.scene.set_entities(shown, data, bp_ptr);
        ep.dirty = true;
        const caliper_scene::StartingCamera start = blueprint_starting_camera(e.panel);
        if (!ep.start_set || !same_starting(start, ep.start)) {
            ep.start = start;
            ep.start_set = true;
        }
    }
    bind_scene(e);
}

void BlueprintRuntime::drop_frame(Entry& e) {
    textures_.release(e.view.texture);
    e.view.texture = nullptr;
    e.view.packed_points.reset();
    e.view.packed_points_version = 0;
    e.view.table_rows_json.reset();
    e.view.table_rows_version = 0;
    e.view.data = PreparedPanel{};
    e.view.source_gate = {};
    e.view.held_sources = false;
    e.view.progress.reset();
    e.last_good.reset();
    e.generation = 0;
    e.stale = true;
}

BlueprintRuntime::Scope BlueprintRuntime::current_scope() const {
    return {history_ ? history_->run() : std::string(), instrument_};
}

void BlueprintRuntime::shutdown_audio() {
    audio_engine_.shutdown();
    if (ui_states_) ui_states_->audio_sync.reset();
}

bool BlueprintRuntime::audio_playing() const {
    return audio_engine_.playing();
}

double BlueprintRuntime::audio_position() const {
    return audio_engine_.position();
}

void BlueprintRuntime::sync_scope() {
    const Scope now = current_scope();
    if (scope_ && *scope_ == now) return;
    bound_evaluations_.values.clear();
    if (scope_) {
        shutdown_audio();
        // Another run, a new run, a fork that becomes the shown run, or another instrument replaces
        // every panel's input: the kept frames and prepared views of the old scope go now.
        ui_states_->retire_live();
        for (auto& [id, host] : ui_states_->hosts)
            if (host) host->reset_frames();
        for (auto& [id, entry] : entries_) drop_frame(entry);
        for (auto& [id, entry] : blueprint_preview_entries_) drop_frame(entry);
        for (auto& [id, entry] : previews_) drop_frame(entry);
    }
    phases_.clear();
    page_open_ = false;
    scope_ = now;
}

void BlueprintRuntime::reset_data_scope() {
    ++instrument_;
    sync_scope();
    // The piece hosts return their borrowed views before the owned views release GPU resources.
    ui_states_->scene_host.reset();
    scenes_->entities.clear();
    scenes_->by_panel.clear();
    ui_states_->last_draw_links = {};

    ProgramHost& programs = ui_states_->active_program_host();
    programs.host.reconcile(blueprint::Blueprint{});
    if (blueprint_) programs.host.reconcile(*blueprint_);
    programs.seen_picks.clear();
    programs.picked.clear();
    programs.host.set_selection({});
    set_instrument_state(values_, history_);
}

void BlueprintRuntime::note_panel(const std::string& panel_id, PanelAnswer answer) {
    drawn_.push_back(panel_id);
    BlueprintPanelPhase& phase = phases_.try_emplace(panel_id, BlueprintPanelPhase::loading).first->second;
    switch (answer) {
        case PanelAnswer::answered: phase = BlueprintPanelPhase::settled; break;   // transitions 2 and 4
        case PanelAnswer::held: phase = BlueprintPanelPhase::held; break;          // transition 3
        // Nothing to keep: a recompiled piece, or an explicit state whose source waits again.
        case PanelAnswer::waiting: phase = BlueprintPanelPhase::loading; break;
    }
}

void BlueprintRuntime::open_page() {
    // A panel in a hidden tab does not draw and does not count; a control leaf has no state.
    if (!page_open_)
        page_open_ = std::none_of(drawn_.begin(), drawn_.end(), [this](const std::string& id) {
            return panel_phase(id) == BlueprintPanelPhase::loading;
        });
}

bool BlueprintRuntime::page_covered() const {
    return blueprint_ && (!page_open_ || !scope_ || !(*scope_ == current_scope()));
}

BlueprintPanelPhase BlueprintRuntime::panel_phase(const std::string& panel_id) const {
    const auto it = phases_.find(panel_id);
    return it == phases_.end() ? BlueprintPanelPhase::loading : it->second;
}

void BlueprintRuntime::set_preview(const blueprint::Panel& panel, const PanelData& data, const blueprint::Blueprint* blueprint) {
    Entry& e = previews_[panel.id];
    e.panel = panel;
    preview_blueprints_[panel.id] = blueprint ? *blueprint : blueprint_ ? *blueprint_ : blueprint::Blueprint{};
    prepare(e, data, blueprint);
}

void BlueprintRuntime::clear_preview(const std::string& panel_id) {
    preview_blueprints_.erase(panel_id);
    auto it = previews_.find(panel_id);
    if (it == previews_.end()) return;
    textures_.release(it->second.view.texture);
    previews_.erase(it);
}

void BlueprintRuntime::update() { update_only(nullptr); }

void BlueprintRuntime::update_only(const BlueprintLayout* shown) {
    if (!blueprint_) return;
    if (source_) {
        const uint64_t r = source_->revision();
        if (r != revision_) {
            revision_ = r;
            invalidate();
        }
    }
    const bool has_ui_panel = std::any_of(
        blueprint_->panels.begin(), blueprint_->panels.end(),
        [](const blueprint::Panel& p) { return p.primitive == blueprint::Primitive::ui; });
    for (auto& kv : entries_) {
        Entry& e = kv.second;
        // Also resolve unplaced scene panels when a UI piece may embed them via scene.begin(..., { panel = "..." }).
        const bool keep_unplaced_scene = has_ui_panel && e.panel.primitive == blueprint::Primitive::scene;
        if (shown && !shown->find(kv.first) && !keep_unplaced_scene) continue;   // a hidden tab waits until it shows
        // A shown panel whose served data has a new generation is resolved
        // again; the probe reads no data.
        if ((e.panel.primitive == blueprint::Primitive::scene && e.panel.entities.empty()) ||
            (e.panel.primitive == blueprint::Primitive::ui && e.panel.bind.empty())) {
            // A scene panel without entities or a ui panel without slot bindings binds no source.
            if (!e.stale) continue;
            PanelData data;
            data.panel = e.panel.id;
            data.primitive = e.panel.primitive;
            prepare(e, data);
            continue;
        }
        if (!e.stale && source_ && source_->generation(*blueprint_, e.panel.id) != e.generation) e.stale = true;
        if (!e.stale) continue;
        PanelData data;
        if (source_) {
            data = source_->resolve(*blueprint_, e.panel.id);
        } else {
            data.panel = e.panel.id;
            data.error = caliper_builder::Error(caliper_codes::kResolveUnavailable, "No source of data is attached.", "");
        }
        prepare(e, data);
        if (!source_) e.view.data.state = {PanelStateKind::offline, "No data source", ""};
    }
    // A preview whose frame a new scope dropped resolves again against the blueprint it was shown with.
    for (auto& [id, e] : previews_) {
        if (!e.stale || (shown && !shown->find(id))) continue;
        const blueprint::Blueprint& bp = preview_blueprints_[id];
        PanelData data;
        if ((e.panel.primitive == blueprint::Primitive::scene && e.panel.entities.empty()) ||
            (e.panel.primitive == blueprint::Primitive::ui && e.panel.bind.empty())) {
            data.panel = id;
            data.primitive = e.panel.primitive;
        } else if (source_) {
            data = source_->resolve(bp, id);
        } else {
            data.panel = id;
            data.error = caliper_builder::Error(caliper_codes::kResolveUnavailable, "No source of data is attached.", "");
        }
        prepare(e, data, &bp);
    }
    if (shown && blueprint_preview_) {
        for (const auto& lp : shown->panels) {
            if (previews_.count(lp.id)) continue;
            const blueprint::Panel* pp = blueprint_preview_->find_panel(lp.id);
            const auto current = entries_.find(lp.id);
            const bool added = blueprint_preview_added_.count(lp.id) != 0;
            if (!pp || (!added && current != entries_.end() && current->second.panel == *pp)) continue;
            Entry& e = blueprint_preview_entries_[lp.id];
            if (e.panel != *pp) {
                e.panel = *pp;
                e.stale = true;
            }
            if (!e.stale) continue;
            PanelData data;
            if ((pp->primitive == blueprint::Primitive::scene && pp->entities.empty()) ||
                (pp->primitive == blueprint::Primitive::ui && pp->bind.empty())) {
                data.panel = lp.id;
                data.primitive = pp->primitive;
            } else if (source_) {
                data = source_->resolve(*blueprint_preview_, lp.id);
            } else {
                data.panel = lp.id;
                data.error = caliper_builder::Error(caliper_codes::kResolveUnavailable, "No source of data is attached.", "");
            }
            prepare(e, data, &*blueprint_preview_);
        }
    }
}

const PreparedPanel* BlueprintRuntime::prepared(const std::string& panel_id) const {
    auto it = entries_.find(panel_id);
    return it == entries_.end() || it->second.stale ? nullptr : &it->second.view.data;
}

const caliper_ui::UiPanelHost* BlueprintRuntime::ui_panel_host(const std::string& panel_id) const {
    const auto it = ui_states_->hosts.find(panel_id);
    return it == ui_states_->hosts.end() ? nullptr : it->second.get();
}

void BlueprintRuntime::collect_loading_sources() const {
    for (const auto& panel : layout_.panels) {
        const auto entry = entries_.find(panel.id);
        if (entry == entries_.end()) continue;
        if (entry->second.panel.primitive == blueprint::Primitive::ui) {
            const auto ui = ui_states_->outputs.find(panel.id);
            if (ui != ui_states_->outputs.end()) ViewLoading::sources(ui->second.source_gate);
        } else {
            ViewLoading::sources(entry->second.view.source_gate);
        }
    }
}

std::string BlueprintRuntime::panel_notice(const std::string& panel_id) const {
    const auto it = ui_states_->drawn_notices.find(panel_id);
    return it == ui_states_->drawn_notices.end() ? std::string() : it->second;
}

std::optional<caliper_ui::UiPanelDrawOutput> BlueprintRuntime::ui_panel_output(const std::string& panel_id) const {
    auto it = ui_states_->outputs.find(panel_id);
    if (it == ui_states_->outputs.end()) return std::nullopt;
    return it->second;
}

std::size_t BlueprintRuntime::collect_ui_panel_garbage(const std::string& panel_id) {
    const auto it = ui_states_->hosts.find(panel_id);
    return it == ui_states_->hosts.end() || !it->second ? 0 : it->second->collect_garbage();
}

std::vector<caliper_ui::UiStateWrite> BlueprintRuntime::take_ui_state_writes() {
    std::vector<caliper_ui::UiStateWrite> out;
    out.swap(ui_states_->pending_writes);
    return out;
}

std::vector<BlueprintRuntime::UiPanelPickWrite> BlueprintRuntime::take_ui_pick_writes() {
    std::vector<UiPanelPickWrite> out;
    out.swap(ui_states_->pending_picks);
    return out;
}

std::vector<BlueprintRuntime::UiPanelCommand> BlueprintRuntime::take_ui_commands() {
    std::vector<UiPanelCommand> out;
    out.swap(ui_states_->pending_commands);
    return out;
}

std::uint64_t BlueprintRuntime::blueprint_generation() const { return ui_states_->blueprint_gen; }

#ifndef __EMSCRIPTEN__
stroke::Controller* BlueprintRuntime::stroke_controller() {
    return ui_states_->stroke ? &*ui_states_->stroke : nullptr;
}

const stroke::Controller* BlueprintRuntime::stroke_controller() const {
    return ui_states_->stroke ? &*ui_states_->stroke : nullptr;
}

const caliper_ui::UiFrameInput* BlueprintRuntime::stroke_frame(const std::string& id) const {
    const auto* pen = stroke_controller();
    const auto* host = ui_panel_host(id);
    if (!pen || !host || !pen->bindings.programs.count(id)) return nullptr;
    return caliper_ui::UiLivePanel::linked_frame(*host, ImGui::GetFrameCount());
}

const stroke::Controller* BlueprintRuntime::stroke_owner(const caliper_builder::CommandInvocation& poll) const {
    // The page checks receipts before draw() retires a changed run or attachment.
    if (!ui_states_->stroke || !blueprint_ || blueprint_->evaluation_owner != poll.evaluation_owner ||
        !history_ || history_->run() != poll.evaluation_run ||
        ui_states_->stroke_attachment != poll.evaluation_attachment ||
        (run_ ? run_->control_session() : std::string{}) != poll.evaluation_attachment) return nullptr;
    return &*ui_states_->stroke;
}
#endif

void BlueprintRuntime::note_command_result(const std::string& panel_id, const std::string& command,
                                           const caliper_builder::CommandResult& result, std::uint64_t generation) {
    if (generation != ui_states_->blueprint_gen) return;
    if (result.ok) {
        ui_states_->command_refusals.erase(panel_id);
        return;
    }
    if (result.error.code == caliper_codes::kCommandNeedsApproval) return;
    ui_states_->command_refusals[panel_id] = {command, result.error};
    ui_states_->command_notice_run = history_ ? history_->run() : std::string();
}

std::map<std::string, std::pair<std::string, caliper_builder::Error>> BlueprintRuntime::command_refusals() const {
    auto refusals = ui_states_->command_refusals;
    // A snapshot can precede the draw that retires a changed run or attachment.
    if (!refusals.empty() && history_ && history_->run() != ui_states_->command_notice_run) refusals.clear();
#ifndef __EMSCRIPTEN__
    if (const auto* pen = ui_states_->combined_stroke()) {
        const auto& panel = pen->bindings.pad;
        const auto attachment = run_ ? run_->control_session() : std::string{};
        const bool current = scope_ && *scope_ == current_scope() && ui_states_->stroke_attachment == attachment;
        auto refusal = current ? ui_states_->command_refusal(panel) : std::nullopt;
        if (refusal) refusals[panel] = std::move(*refusal);
        else refusals.erase(panel);
    }
#endif
    return refusals;
}

std::vector<BlueprintRuntime::ForeignPieceApproval> BlueprintRuntime::take_foreign_piece_approvals() {
    std::vector<ForeignPieceApproval> out;
    out.swap(ui_states_->pending_foreign_approvals);
    return out;
}

std::map<std::string, ImRect> BlueprintRuntime::foreign_approve_rects() const {
    return ui_states_->foreign_approve_rects;
}

void BlueprintRuntime::flush_ui_state_writes() {
    auto writes = take_ui_state_writes();
    auto picks = take_ui_pick_writes();
    std::vector<caliper_ui::UiCursorWrite> cursors;
    cursors.swap(ui_states_->pending_cursor_writes);
    const blueprint::Blueprint* shown =
        blueprint_preview_ ? &*blueprint_preview_ : blueprint_ ? &*blueprint_ : nullptr;
    ProgramHost& ph = ui_states_->active_program_host();
    if (values_) {
        apply_ui_state_writes(shown, writes, values_, events_);
        for (const auto& pw : picks) apply_ui_pick_write(ph, pw.panel_id, pw.pick, values_, events_, {}, shown);
    }
    if (history_) {
        apply_ui_cursor_writes(ph, cursors, history_, values_, events_);
    }
}

void BlueprintRuntime::draw_tabs(const BlueprintLayoutTabs& t, const BlueprintLook& L,
                                 [[maybe_unused]] const std::set<std::string>& drawn_native_pieces) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 a(t.bar.x, t.bar.y), b(t.bar.right(), t.bar.bottom());
    dl->AddRectFilled(a, b, L.ground);
    dl->AddRectFilled(ImVec2(a.x, b.y - 1.0f), b, L.rule);
    const float s = L.text_scale, pad = std::round(12.0f * s);
    float x = a.x;
    for (size_t i = 0; i < t.labels.size(); ++i) {
        const std::string label = fit_text(L.ui, L.ui_size, t.labels[i], std::max(0.0f, b.x - x - 2.0f * pad));
        if (label.empty()) break;
        const ImVec2 ts = text_size(L.ui, L.ui_size, label);
        const ImVec2 p0(x, a.y), p1(x + ts.x + 2.0f * pad, b.y);
        const bool active = (int)i == t.active;
        ImGui::SetCursorScreenPos(p0);
        ImGui::PushID(t.path.c_str());
        ImGui::PushID((int)i);
        const bool clicked = ImGui::InvisibleButton("##blueprint.tab", ImVec2(p1.x - p0.x, std::max(1.0f, p1.y - p0.y)));
        const bool hovered = ImGui::IsItemHovered();
        ImGui::PopID();
        ImGui::PopID();
        if (clicked) tabs_[t.path] = (int)i;
        if (active) {
            dl->AddRectFilled(p0, ImVec2(p1.x, b.y), L.plate);
            dl->AddRectFilled(p0, ImVec2(p1.x, p0.y + 1.0f), L.accent);   // the bronze overline
        } else if (hovered) {
            dl->AddRectFilled(p0, ImVec2(p1.x, b.y - 1.0f), L.plate_hover);
        }
        dl->AddRectFilled(ImVec2(p1.x, a.y), ImVec2(p1.x + 1.0f, b.y), L.rule);
        text_at(dl, L.ui, L.ui_size, ImVec2(x + pad, a.y + (t.bar.h - ts.y) * 0.5f), active ? L.text : L.secondary,
                label);
        x = p1.x + 1.0f;
    }
    // The shown tab's info string, when the tab is a panel, at the bar's right.
    const std::string shown = t.path.empty() ? std::to_string(t.active) : t.path + "." + std::to_string(t.active);
    for (const auto& lp : layout_.panels) {
        if (lp.path != shown || !lp.tab) continue;
        auto pv = previews_.find(lp.id);
        auto it = entries_.find(lp.id);
        const Entry* e = pv != previews_.end() ? &pv->second : it != entries_.end() ? &it->second : nullptr;
        if (!e) break;
        float left = x + 14.0f * s;
        if (pv != previews_.end()) {
            // A tab drawn from a preview: the PREVIEW tag after the tabs.
            const float th = text_size(L.ui, L.small_size, "P").y;
            if (left + preview_tag_width(L) < b.x - std::round(8.0f * s))
                preview_tag(dl, L, ImVec2(std::round(left), std::round(a.y + (t.bar.h - th) * 0.5f)));
            left += preview_tag_width(L) + 14.0f * s;
        }
        if (!e->view.data.state.ready()) break;
        const std::string clean_info = caliper_alive::sanitize_view_header_info(e->view.data.info);
        std::optional<caliper_alive::PanelHeaderFreshness> fresh;
        if (history_ && history_->frame_cursor().live && !blueprint_preview_ && pv == previews_.end()) {
#ifndef __EMSCRIPTEN__
            if (ui_states_->live && e->view.data.primitive == blueprint::Primitive::ui) {
                const auto output = ui_states_->outputs.find(lp.id);
                if (drawn_native_pieces.count(lp.id) && output != ui_states_->outputs.end())
                    fresh = displayed_ui_header(lp.id, &output->second);
            } else
#endif
            if (!e->view.held_sources)
                fresh = caliper_alive::query_panel_header_freshness(e->view.data.id);
        }
        const float right = b.x - std::round(8.0f * s);
        const float avail_w = right - left;
        if (fresh && !fresh->step_text.empty() && avail_w > 0.0f) {
            std::string tail;
            if (fresh->is_behind && !fresh->age_text.empty()) tail += " \xC2\xB7 " + fresh->age_text;
            if (!clean_info.empty()) tail += " \xC2\xB7 " + clean_info;
            const ImVec2 step_sz = text_size(L.mono, L.mono_size, fresh->step_text);
            const ImU32 step_col = fresh->is_behind ? sternbild::col::primary_action : L.faint;
            if (step_sz.x <= avail_w) {
                const std::string fit_tail =
                    tail.empty() ? std::string() : fit_text(L.mono, L.mono_size, tail, avail_w - step_sz.x);
                const ImVec2 tail_sz =
                    fit_tail.empty() ? ImVec2(0.0f, 0.0f) : text_size(L.mono, L.mono_size, fit_tail);
                const float draw_x = right - (step_sz.x + tail_sz.x);
                text_at(dl, L.mono, L.mono_size, ImVec2(draw_x, a.y + (t.bar.h - step_sz.y) * 0.5f),
                        step_col, fresh->step_text);
                if (!fit_tail.empty()) {
                    text_at(dl, L.mono, L.mono_size,
                            ImVec2(draw_x + step_sz.x, a.y + (t.bar.h - tail_sz.y) * 0.5f), L.faint, fit_tail);
                }
            } else {
                const std::string fit_step = fit_text(L.mono, L.mono_size, fresh->step_text, avail_w);
                if (!fit_step.empty()) {
                    const ImVec2 is = text_size(L.mono, L.mono_size, fit_step);
                    text_at(dl, L.mono, L.mono_size, ImVec2(right - is.x, a.y + (t.bar.h - is.y) * 0.5f),
                            step_col, fit_step);
                }
            }
            break;
        }
        if (clean_info.empty()) break;
        const std::string info = fit_text(L.mono, L.mono_size, clean_info, avail_w);
        if (info.empty()) break;
        const ImVec2 is = text_size(L.mono, L.mono_size, info);
        text_at(dl, L.mono, L.mono_size, ImVec2(right - is.x, a.y + (t.bar.h - is.y) * 0.5f), L.faint, info);
        break;
    }
}

// ---- the selection's rows and the blueprint's preview ----------------------------------------

BlueprintSelectionRows blueprint_selection_rows(const PreparedPanel& p, const BlueprintSelection& sel, size_t max_rows) {
    BlueprintSelectionRows out;
    if (sel.empty() || sel.panel != p.id) return out;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (sel.kind == BlueprintSelection::Kind::range && p.primitive == blueprint::Primitive::series && !p.series.lines.empty()) {
        const PreparedSeries& S = p.series;
        out.columns.push_back(S.x_name.empty() ? "x" : S.x_name);
        for (const auto& l : S.lines) out.columns.push_back(l.name);
        const SeriesLine& first = S.lines.front();
        for (size_t i = 0; i < first.x.size(); ++i) {
            const double x = first.x[i];
            if (x < sel.x0 || x > sel.x1) continue;
            ++out.total;
            if (out.rows.size() >= max_rows) continue;
            std::vector<double> row{x};
            for (const auto& l : S.lines) {
                double y = nan;
                if (l.x.size() == first.x.size() && i < l.y.size() && l.x[i] == x) {
                    y = l.y[i];
                } else {
                    const auto it = std::lower_bound(l.x.begin(), l.x.end(), x);
                    // A line's y can be shorter than its x: no value there.
                    const size_t k = (size_t)(it - l.x.begin());
                    if (it != l.x.end() && *it == x && k < l.y.size()) y = l.y[k];
                }
                row.push_back(y);
            }
            out.rows.push_back(std::move(row));
        }
    } else if (sel.kind == BlueprintSelection::Kind::points && p.primitive == blueprint::Primitive::points && !p.points.three_d) {
        const PreparedPoints& P = p.points;
        out.columns = {p.x_label.empty() ? "x" : p.x_label, p.y_label.empty() ? "y" : p.y_label};
        for (size_t i = 0; i < P.x.size() && i < P.y.size(); ++i) {
            if (P.x[i] < sel.x0 || P.x[i] > sel.x1 || P.y[i] < sel.y0 || P.y[i] > sel.y1) continue;
            ++out.total;
            if (out.rows.size() < max_rows) out.rows.push_back({(double)P.x[i], (double)P.y[i]});
        }
    }
    return out;
}

void BlueprintRuntime::set_blueprint_preview(const blueprint::Blueprint& s, std::set<std::string> added) {
    if (blueprint_preview_ && *blueprint_preview_ == s && blueprint_preview_added_ == added) return;
    ui_states_->retire_live();
    blueprint_preview_ = s;
    blueprint_preview_added_ = std::move(added);
    for (auto& e : blueprint_preview_entries_) {
        e.second.stale = true;
        const blueprint::Panel* p = s.find_panel(e.first);
        if (p) e.second.panel = *p;
    }
    ++ui_states_->blueprint_gen;
}

void BlueprintRuntime::clear_blueprint_preview() {
    if (blueprint_preview_) ui_states_->retire_live();
    for (auto& e : blueprint_preview_entries_) textures_.release(e.second.view.texture);
    blueprint_preview_entries_.clear();
    blueprint_preview_.reset();
    blueprint_preview_added_.clear();
    ++ui_states_->blueprint_gen;
}

// The panels whose script program runs at a lower rate by its own limits.time_ms
// (program.slow_pass), each with the largest median pass time of such programs: the panel of a
// geometry output or of a piece instance, and a panel that shows the view program.<id> of a
// pixels or tensor output.
std::map<std::string, double> slow_program_panels(const blueprint::Blueprint& bp,
                                                  const std::vector<caliper_builder::ProgramStatus>& statuses) {
    std::map<std::string, double> out;
    for (const caliper_builder::ProgramStatus& s : statuses) {
        if (s.state != "running" || !s.warning || s.warning->code != caliper_codes::kProgramSlowPass) continue;
        const double ms = s.median_pass_ms.value_or(s.last_pass_ms.value_or(0.0));
        auto note = [&](const std::string& panel) {
            double& v = out[panel];
            v = std::max(v, ms);
        };
        if (!s.panel.empty()) {
            note(s.panel);
            continue;
        }
        const std::string catalog = "live:program." + s.id;
        for (const blueprint::Panel& panel : bp.panels)
            for (const auto& [slot, value] : panel.bind)
                for (const std::string& b : value.bindings) {
                    bool shows = b == catalog;
                    if (!shows && b.find(':') == std::string::npos) {
                        const std::string root = blueprint_root_source_id(bp, b);
                        for (const blueprint::Source& src : bp.sources)
                            if (src.id == root && src.catalog && *src.catalog == catalog) shows = true;
                    }
                    if (shows) note(panel.id);
                }
    }
    return out;
}

void BlueprintRuntime::draw(const ImRect& area, const BlueprintLook& L) {
    slow_panels_.clear();
    if (script_statuses_ && blueprint_) slow_panels_ = slow_program_panels(*blueprint_, script_statuses_());
    textures_.collect();
    // A refusal belongs to the run it happened in.
    if (!ui_states_->command_refusals.empty() && history_ && history_->run() != ui_states_->command_notice_run) {
        ui_states_->command_refusals.clear();
    }
    ui_states_->scene_host.merge_key_masks(&ui_states_->key_spaces.snapshots);
    ui_states_->pending_writes.clear();
    ui_states_->pending_picks.clear();
    ui_states_->pending_cursor_writes.clear();
    ui_states_->pending_commands.clear();
    ui_states_->pending_foreign_approvals.clear();
    ui_states_->foreign_approve_rects.clear();
    ui_states_->last_draw_links = DrawLinkEvents{};
    ++ui_states_->frame_counter;
    // A kept frame belongs to one scope: the run identity and the instrument.
    sync_scope();
    // Stop owns this press before shortcuts, drag priority and popup routing.
    if (ui_states_->live) {
        for (auto& [id, host] : ui_states_->hosts) {
            if (!host || !host->control_press()) continue;
            ui_states_->last_hovered.erase(id);
            ui_states_->key_spaces.clear_stale_implicit_hovers([&](const auto& owner) { return owner != id; });
            ui_states_->last_interacted_ui_panel.clear();
            ui_states_->last_interacted_control = false;
            break;
        }
    }
    drawn_.clear();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    // The rules between the panels: the area in the rule colour, which the
    // panels leave showing in the gaps of the layout.
    dl->AddRectFilled(area.Min, area.Max, L.rule);
    layout_ = {};
    if (!blueprint_) return;
    const blueprint::Blueprint& shown = blueprint_preview_ ? *blueprint_preview_ : *blueprint_;
    BlueprintLiveHost instruments = instrument_host(&shown);
    // Scene annotations and the panel layout read the same sources throughout this draw.
    struct RestoreFrameInstruments {
        const BlueprintLiveHost*& frame;
        const BlueprintLiveHost* previous;
        ~RestoreFrameInstruments() { frame = previous; }
    } restore{frame_instruments_, std::exchange(frame_instruments_, &instruments)};
    const std::string displayed_run = history_ ? history_->run() : std::string();
    // Every read of a served source in this frame comes from one state of it (DataSources::Frame).
    std::optional<caliper_builder::DataSources::Frame> frame;
    if (instruments.sources) frame.emplace(*instruments.sources);
    {
        std::optional<bool> attached;
        ui_states_->run_state.reset();
        if (run_) {
            const caliper_builder::RunState run_now = run_->state();
            attached = run_now.attached;
            if (run_now.attached) ui_states_->run_state = run_now.state;
        }
        ui_states_->active_program_host().host.set_attachment(attached);
    }
    // The instruments' keys and the transport's play, once a frame
    // (blueprint_shortcuts.h, blueprint_transport.h).
    const bool shortcuts_changed = handle_instrument_keys(shown, instruments);
    const bool transport_keys_changed = handle_transport_keys(shown, instruments);
    ui_states_->last_draw_links.shortcuts_changed = shortcuts_changed;
    ui_states_->last_draw_links.transport_keys_changed = transport_keys_changed;
    if (!caliper_audio::enabled() || !audio_engine_.playing()) {
        tick_transport(instruments, ImGui::GetIO().DeltaTime);
    }
    give_program_cursor(ui_states_->active_program_host(), history_);
    const auto root = layout_override_ ? *layout_override_ : caliper_builder::effective_layout(shown);
    if (!root) {
        if (layout_override_) layout_ = {};
        open_page();   // no data panel draws
        dl->AddRectFilled(area.Min, area.Max, L.ground);
        if (empty_hint_.empty()) draw_state({PanelStateKind::empty, "No panels", shown.instrument.title.value_or("")}, area, L);
        else draw_hint("No panels", empty_hint_, area, L);
        return;
    }
    BlueprintLayoutMetrics m = BlueprintLayoutMetrics::for_text_scale(L.text_scale);
    m.control_height = [&L](const blueprint::Control& c) { return blueprint_control_height(c, L); };
    layout_ = compute_blueprint_layout(*root, shown, {area.Min.x, area.Min.y, area.GetWidth(), area.GetHeight()}, m, tabs_);
    // Only the panels shown are resolved; a panel in a hidden tab is resolved
    // when its tab is chosen.
    update_only(&layout_);
    if (caliper_audio::enabled() && ui_states_->audio_sync.loaded.has_value() && history_ != nullptr) {
        const caliper_builder::CursorState cur = history_->cursor();
        const std::int64_t cur_step = cur.live ? cur.latest : cur.step;
        if (ui_states_->audio_sync.cursor_step.has_value() && *ui_states_->audio_sync.cursor_step != cur_step) {
            audio_engine_.pause();
            ui_states_->audio_sync.cursor_step = cur_step;
            const auto eit = entries_.find(ui_states_->audio_sync.loaded->panel_id);
            if (eit != entries_.end()) {
                const auto rit = eit->second.view.data.ui.raw_sources.find(ui_states_->audio_sync.loaded->slot);
                if (rit != eit->second.view.data.ui.raw_sources.end()) {
                    if (auto clip = audio_clip_data_from_tensor(rit->second.tensor)) {
                        audio_engine_.set_clip(std::move(clip), /*reset_playhead=*/true);
                        ui_states_->audio_sync.loaded = UiPanelStates::make_audio_track_identity(
                            ui_states_->audio_sync.loaded->panel_id,
                            ui_states_->audio_sync.loaded->slot,
                            rit->second);
                    }
                }
            }
        }
    }
    const nlohmann::json run_prog = run_ ? run_->progress_state() : nlohmann::json();
    const double run_elapsed = caliper_builder::progress_elapsed_seconds(run_prog);
    const std::string run_state = run_prog.is_object() ? run_prog.value("state", std::string()) : std::string();
    const bool run_active = !run_state.empty() && run_state != "ready" && run_state != "idle";

    auto is_ui_panel = [&](const BlueprintLayoutPanel& lp) -> bool {
        if (lp.control) return false;
        if (const auto pv = previews_.find(lp.id); pv != previews_.end())
            return pv->second.panel.primitive == blueprint::Primitive::ui;
        if (const blueprint::Panel* sp = shown.find_panel(lp.id))
            return sp->primitive == blueprint::Primitive::ui;
        return false;
    };

#ifdef __EMSCRIPTEN__
    const std::size_t browser_panels = ui_states_->live ? std::count_if(layout_.panels.begin(), layout_.panels.end(),
        [&](const BlueprintLayoutPanel& lp) {
            if (!is_ui_panel(lp) || lp.rect.w < 1.0f || lp.rect.h < 1.0f) return false;
            const auto host = ui_states_->hosts.find(lp.id);
            if (host != ui_states_->hosts.end() && host->second && host->second->stopped()) return false;
            return std::any_of(shown.programs.begin(), shown.programs.end(), [&](const blueprint::Program& program) {
                return program.piece && program.panel == lp.id;
            });
        }) : 0;
#endif

    std::vector<std::string> live_compiles;
    std::set<std::string> drawn_native_pieces;
#ifndef __EMSCRIPTEN__
    struct DeferredUiInfo {
        ImDrawList* list;
        ImRect strip, clip;
        std::string panel, title, info;
        bool live;
    };
    std::vector<DeferredUiInfo> deferred_ui_info;
#endif
    auto panel_uses_live_source = [&](const blueprint::Panel& p) -> bool {
        auto is_live = [&](const std::string& binding) -> bool {
            const std::string src_id = binding.substr(0, binding.find('.'));
            const blueprint::Source* src = shown.find_source(src_id);
            for (int hop = 0; src && hop < 64; ++hop) {
                if (src->catalog && src->catalog->compare(0, 5, "live:") == 0) return true;
                src = src->from ? shown.find_source(*src->from) : nullptr;
            }
            return false;
        };
        for (const auto& [slot, bs] : p.bind)
            for (const std::string& b : bs.bindings)
                if (is_live(b)) return true;
        for (const blueprint::Entity& ent : p.entities)
            if (ent.source && is_live(*ent.source)) return true;
        return false;
    };

#ifndef __EMSCRIPTEN__
    if (ui_states_->stroke && (blueprint_preview_ || !previews_.empty() ||
        ui_states_->stroke_attachment != (run_ ? run_->control_session() : std::string{})))
        ui_states_->retire_live();
    if (ui_states_->live && history_ && !blueprint_preview_ && previews_.empty() && !ui_states_->checked_stroke) {
        if (auto group = stroke::Bindings::from(shown)) {
            // An individual preview can leave an ordinary draw in flight. It
            // must not supply the first inputs or pixels of a new group.
            for (const auto& [id, program] : group->programs) {
                ui_states_->hosts.erase(id);
                ui_states_->outputs.erase(id);
                ui_states_->piece_scenes.erase(id);
            }
            ui_states_->stroke.emplace(std::move(*group), *history_);
            ui_states_->stroke_attachment = run_ ? run_->control_session() : std::string{};
        }
        ui_states_->checked_stroke = true;
    }
    stroke::Controller::Placements placements;
    stroke::Controller* pen = nullptr;
    bool pad_last = false;
#endif

    caliper_ui::UiLiveFrameBudget live_display_budget;
    std::map<std::string, float> reserved_bands;
    auto panel_band_for = [&](const std::string& panel_id, const ImRect& r, bool show_title, bool preview) -> float {
        if (const auto it = reserved_bands.find(panel_id); it != reserved_bands.end()) return it->second;
        float band = 0.0f;
        if (reserve_) {
            BlueprintPanelFrame pre;
            pre.id = panel_id;
            pre.rect = r;
            pre.header = ImRect(r.Min, ImVec2(r.Max.x, r.Min.y + blueprint_panel_strip_height(L, show_title, r.GetHeight())));
            pre.band = ImRect(pre.header.GetBL(), pre.header.GetBR());
            pre.preview = preview;
            band = reserve_(pre);
        }
        reserved_bands.emplace(panel_id, band);
        return band;
    };
    auto ui_panel_cache_key = [&](const blueprint::Program& prog, const std::string& workspace,
                                  bool panel_preview) -> std::string {
        const blueprint::PieceRef& ref = *prog.piece;
        return prog.id + "\x1f" + ref.name + "@" + std::to_string(ref.version) + "\x1f" +
            blueprint::piece_from_name(ref.from) + "\x1f" + ref.hash + "\x1f" + workspace + "\x1f" +
            std::to_string(ui_states_->blueprint_gen) + (panel_preview ? "\x1f" "1" : "\x1f" "0");
    };
    auto resolve_panel_legacy_hover = [&](const std::string& panel_id,
                                          const std::map<std::string, caliper_ui::UiPickData>& prior_implicit_hovers)
        -> const nlohmann::json* {
        if (const auto hit = ui_states_->last_hovered.find(panel_id); hit != ui_states_->last_hovered.end()) {
            bool omit_legacy_hover = false;
            if (hit->second.is_object()) {
                const std::string hsp =
                    (hit->second.contains("space") && hit->second["space"].is_string())
                        ? hit->second["space"].get<std::string>()
                        : std::string("default");
                if (prior_implicit_hovers.count(hsp) > 0) omit_legacy_hover = true;
            }
            if (!omit_legacy_hover) return &hit->second;
        }
        return nullptr;
    };
    auto make_panel_ui_frame_input = [&](const std::string& panel_id, const blueprint::Program& prog,
                                         const ResolvedUiProgram& resolved, const ImRect& content, bool viewer_only,
                                         const PreparedUi& ui_data, bool title_strip) {
        std::map<std::string, caliper_ui::UiKeySpaceSnapshot> read_key_spaces;
        std::map<std::string, caliper_ui::UiPickData> prior_implicit_hovers;
        ui_states_->key_spaces.build_read_snapshot(panel_id, &read_key_spaces, &prior_implicit_hovers);
        if (!ui_states_->live) ui_states_->provider(panel_id).merge_key_masks(&read_key_spaces);
        const auto* hovered = resolve_panel_legacy_hover(panel_id, prior_implicit_hovers);
        auto input = build_ui_frame_input(
            shown, panel_id, prog, resolved, content, ui_states_->frame_counter,
            viewer_only, values_, history_, ui_data, hovered,
            &read_key_spaces, ui_states_->key_spaces.global_version,
            ui_states_->key_spaces.next_seq, &ui_states_->key_spaces.panel_selection_space,
            &prior_implicit_hovers);
        input.can_evaluate = ui_states_->can_evaluate;
        input.run_state = ui_states_->run_state;
        input.run = displayed_run;
        input.held_mark_in_chrome = title_strip;
#ifdef __EMSCRIPTEN__
        input.snapshot_pending = ui_states_->live && source_ && source_->frame_held();
        input.browser_panels = browser_panels;
        if (ui_states_->live && browser_audio_.read) input.audio = browser_audio_.read(panel_id);
#else
        // Both kick and draw must see the same pinned pair, including on first load.
        if (pen && pen->bindings.programs.count(panel_id) && pen->bindings.programs.at(panel_id) == prog.id)
            pen->prepare(input, false, values_);
#endif
        return input;
    };
    auto apply_panel_output = [&](const std::string& panel_id, const std::string& program_id,
                                  [[maybe_unused]] const PreparedUi& ui_data, const caliper_ui::UiFrameInput& input,
                                  caliper_ui::UiPanelDrawOutput& out, bool panel_preview,
                                  bool* out_changed, bool* out_cursor_changed) {
        const bool live = ui_states_->live;
        const bool accepted = out.error.ok() && (!live || out.published);
        if (live && out.published) {
#ifndef __EMSCRIPTEN__
            ui_states_->provider(panel_id).merge_key_masks(&ui_states_->key_spaces.snapshots);
#endif
            const auto& host = ui_states_->hosts.at(panel_id);
            if (caliper_ui::UiPieceInput::pointer_owner(*ImGui::GetCurrentContext()) != &host->piece_input()) {
                // A held answer cannot put back a hover that the display already retired.
                auto& writes = out.hover_writes;
                writes.erase(std::remove_if(writes.begin(), writes.end(),
                    [](const auto& w) { return !w.explicit_write; }), writes.end());
                out.hover_pick.reset();
            }
        }
        if (!panel_preview && accepted) {
            if (values_ != nullptr) {
                if (apply_ui_state_writes(&shown, out.state_writes, values_, events_) && out_changed)
                    *out_changed = true;
            } else {
                for (const auto& w : out.state_writes) ui_states_->pending_writes.push_back(w);
            }
            if (!out.pick_writes.empty()) {
                for (const auto& pw : out.pick_writes) {
                    std::vector<std::string> cleared_panels;
                    if (ui_states_->key_spaces.apply_pick_write(panel_id, pw, &cleared_panels) &&
                        out_changed)
                        *out_changed = true;
                    if (values_ != nullptr) {
                        if (apply_ui_pick_write(ui_states_->active_program_host(), panel_id, pw, values_,
                                                events_, cleared_panels, &shown) &&
                            out_changed)
                            *out_changed = true;
                    } else {
                        ui_states_->pending_picks.push_back(UiPanelPickWrite{panel_id, pw});
                    }
                }
            } else if (out.pick_write.has_value()) {
                std::vector<std::string> cleared_panels;
                if (ui_states_->key_spaces.apply_pick_write(panel_id, *out.pick_write, &cleared_panels) &&
                    out_changed)
                    *out_changed = true;
                if (values_ != nullptr) {
                    if (apply_ui_pick_write(ui_states_->active_program_host(), panel_id, *out.pick_write,
                                            values_, events_, cleared_panels, &shown) &&
                        out_changed)
                        *out_changed = true;
                } else {
                    ui_states_->pending_picks.push_back(UiPanelPickWrite{panel_id, *out.pick_write});
                }
            }
            {
                std::vector<std::string> cleared_hover_owners;
                if (ui_states_->key_spaces.apply_hover_writes(
                        panel_id, out.hover_writes, 0, /*is_final_frame_flush=*/true,
                        &cleared_hover_owners) &&
                    out_changed) {
                    *out_changed = true;
                }
                for (const std::string& owner : cleared_hover_owners)
                    ui_states_->last_hovered.erase(owner);
            }
            if (history_ != nullptr) {
                if (apply_ui_cursor_writes(ui_states_->active_program_host(), out.cursor_writes, history_, values_, events_)) {
                    if (out_changed) *out_changed = true;
                    if (out_cursor_changed) *out_cursor_changed = true;
                }
            } else {
                for (const auto& cw : out.cursor_writes) ui_states_->pending_cursor_writes.push_back(cw);
            }
            if (caliper_audio::enabled() && !out.audio_actions.empty()) {
#ifdef __EMSCRIPTEN__
                if (live && browser_audio_.submit && !out.error_card && !out.partial_frame) {
                    const auto step = browser_audio_.submit(panel_id, out.audio_actions);
                    if (step && history_) {
                        auto cursor = history_->cursor();
                        if (cursor.live || cursor.playing) {
                            cursor.live = cursor.playing = false;
                            cursor.step = *step;
                            const auto after = history_->set_cursor(cursor);
                            if (values_) values_->set_cursor(after);
                            give_program_cursor(ui_states_->active_program_host(), history_);
                            if (out_changed) *out_changed = true;
                            if (out_cursor_changed) *out_cursor_changed = true;
                        }
                    }
                }
#else
                auto resolve_audio_slot = [&](const std::string& requested) -> std::string {
                    if (!requested.empty()) return requested;
                    if (ui_states_->audio_sync.loaded.has_value() &&
                        ui_states_->audio_sync.loaded->panel_id == panel_id) {
                        return ui_states_->audio_sync.loaded->slot;
                    }
                    if (input.audio.clips.size() == 1) {
                        return input.audio.clips.begin()->first;
                    }
                    return {};
                };
                for (const caliper_ui::UiAudioAction& act : out.audio_actions) {
                    if (act.kind == caliper_ui::UiAudioAction::Kind::play) {
                        const std::string slot = resolve_audio_slot(act.source);
                        const auto rit = ui_data.raw_sources.find(slot);
                        if (rit == ui_data.raw_sources.end()) continue;
                        const auto id =
                            UiPanelStates::make_audio_track_identity(panel_id, slot, rit->second);
                        if (!ui_states_->audio_sync.loaded.has_value() ||
                            *ui_states_->audio_sync.loaded != id) {
                            auto clip = audio_clip_data_from_tensor(rit->second.tensor);
                            if (!clip) continue;
                            if (!audio_engine_.set_clip(std::move(clip), /*reset_playhead=*/true)) {
                                continue;
                            }
                            ui_states_->audio_sync.loaded = id;
                        }
                        if (history_ != nullptr) {
                            const caliper_builder::CursorState cur = history_->cursor();
                            if (cur.live || cur.playing) {
                                caliper_builder::CursorState want = cur;
                                want.step = rit->second.step.value_or(cur.live ? cur.latest : cur.step);
                                want.live = false;
                                want.playing = false;
                                const caliper_builder::CursorState after = history_->set_cursor(want);
                                if (values_) values_->set_cursor(after);
                                give_program_cursor(ui_states_->active_program_host(), history_);
                                if (out_changed) *out_changed = true;
                                if (out_cursor_changed) *out_cursor_changed = true;
                                ui_states_->audio_sync.cursor_step = after.step;
                            } else {
                                ui_states_->audio_sync.cursor_step = cur.step;
                            }
                        }
                        audio_engine_.play();
                    } else if (act.kind == caliper_ui::UiAudioAction::Kind::pause) {
                        audio_engine_.pause();
                    } else if (act.kind == caliper_ui::UiAudioAction::Kind::seek) {
                        const std::string slot = resolve_audio_slot(act.source);
                        if (!slot.empty()) {
                            const auto rit = ui_data.raw_sources.find(slot);
                            if (rit != ui_data.raw_sources.end()) {
                                const auto id =
                                    UiPanelStates::make_audio_track_identity(panel_id, slot, rit->second);
                                if (!ui_states_->audio_sync.loaded.has_value() ||
                                    *ui_states_->audio_sync.loaded != id) {
                                    if (auto clip = audio_clip_data_from_tensor(rit->second.tensor)) {
                                        if (audio_engine_.set_clip(std::move(clip), /*reset_playhead=*/false)) {
                                            ui_states_->audio_sync.loaded = id;
                                            if (history_) {
                                                const caliper_builder::CursorState cur = history_->cursor();
                                                ui_states_->audio_sync.cursor_step =
                                                    cur.live ? cur.latest : cur.step;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        audio_engine_.seek(act.seconds);
                    }
                }
#endif
            }
        }
        // A scan can request evaluation before it publishes its completed frame.
        if (!input.viewer_only && out.error.ok()) {
            for (const auto& cmd : out.commands) {
#ifndef __EMSCRIPTEN__
                if (cmd.name == "stroke.edit") continue;
                if (cmd.name == "run.eval" && pen && pen->bindings.combined && pen->bindings.programs.count(panel_id))
                    continue;
#endif
                ui_states_->pending_commands.push_back(UiPanelCommand{panel_id, program_id, cmd});
            }
        }
        if (accepted) {
            if (out.hover_pick.has_value())
                ui_states_->last_hovered[panel_id] = caliper_ui::ui_pick_data_to_json(*out.hover_pick);
            else
                ui_states_->last_hovered.erase(panel_id);
        }
    };
    auto draw_layout_panel = [&](const BlueprintLayoutPanel& lp,
                                 const std::map<std::string, caliper_draw::DrawStatus>& draw_statuses,
                                 bool* out_changed, bool* out_cursor_changed) {
        if (lp.control) {
            // A control leaf (blueprint version 1): its widget, drawn by blueprint_controls.cpp.
            const blueprint::Control* c = shown.find_control(lp.id);
            const ImRect r(ImVec2(lp.rect.x, lp.rect.y), ImVec2(lp.rect.right(), lp.rect.bottom()));
            if (c && r.GetWidth() >= 1.0f && r.GetHeight() >= 1.0f) {
                const bool changed = draw_control(*c, r, L);
                if (changed && out_changed) *out_changed = true;
                if (changed && out_cursor_changed && c->kind == blueprint::ControlKind::transport)
                    *out_cursor_changed = true;
            }
            return;
        }
        auto pv = previews_.find(lp.id);
        const bool preview = pv != previews_.end();
        auto it = entries_.find(lp.id);
        // A panel the blueprint's preview adds or changes: from the preview.
        Entry* whole = nullptr;
        bool added = false;
        if (blueprint_preview_ && !preview) {
            const blueprint::Panel* pp = blueprint_preview_->find_panel(lp.id);
            added = blueprint_preview_added_.count(lp.id) != 0;
            if (pp && (added || it == entries_.end() || it->second.panel != *pp)) {
                Entry& e = blueprint_preview_entries_[lp.id];
                if (e.panel != *pp) {
                    e.panel = *pp;
                    e.stale = true;
                }
                if (e.stale) {
                    PanelData data;
                    if ((pp->primitive == blueprint::Primitive::scene && pp->entities.empty()) ||
                        (pp->primitive == blueprint::Primitive::ui && pp->bind.empty())) {
                        data.panel = lp.id;
                        data.primitive = pp->primitive;
                    } else if (source_) {
                        data = source_->resolve(*blueprint_preview_, lp.id);
                    } else {
                        data.panel = lp.id;
                        data.error = caliper_builder::Error(caliper_codes::kResolveUnavailable, "No source of data is attached.", "");
                    }
                    prepare(e, data, &*blueprint_preview_);
                }
                whole = &e;
            }
        }
        if (!preview && !whole && it == entries_.end()) return;
        Entry& e = preview ? pv->second : whole ? *whole : it->second;
        e.view.key = &key_;
        e.view.show_title = !lp.tab;
        e.view.preview = preview || whole != nullptr;
        e.view.added = added;
        e.view.selection = &selection_;
        e.view.progress.reset();
#ifndef __EMSCRIPTEN__
        const bool linked = pen && pen->bindings.programs.count(lp.id);
        // Evaluation slots are supplied below from a single complete selection.
        // The only independent input, the filter inset, is optional here.
        if (linked) e.view.data.state = {};
#endif
        const UiPanelStates::SceneReviewEntry* scene_review = nullptr;
        if ((e.view.data.primitive == blueprint::Primitive::scene ||
             e.view.data.primitive == blueprint::Primitive::ui) &&
            shown.provenance.foreign) {
            const std::string workspace = ui_states_->active_workspace();
            const std::string rkey =
                lp.id + "\x1f" + workspace + "\x1f" + std::to_string(ui_states_->blueprint_gen) +
                (e.view.preview ? "\x1f" "1" : "\x1f" "0");
            UiPanelStates::SceneReviewEntry& sre = ui_states_->scene_review_cache[lp.id];
            if (sre.key != rkey) {
                sre = UiPanelStates::SceneReviewEntry{};
                sre.key = rkey;
                namespace pg = caliper_builder::programs;
                const caliper_builder::WorkspacePieces& pieces = ui_states_->workspace_pieces_for(workspace);
                for (const blueprint::Program& p : shown.programs) {
                    if (!p.piece || p.panel.value_or("") != lp.id) continue;
                    const blueprint::PieceRef& ref = *p.piece;
                    const caliper_builder::FoundPiece fp = caliper_builder::resolve_blueprint_pin(
                        caliper_builder::PieceLibrary::builtin(), pieces, shown, ref);
                    if (fp.error) continue;
                    if (e.view.data.primitive == blueprint::Primitive::ui && !fp.piece.draw) continue;
                    const std::string hash = pg::piece_hash(fp.piece);
                    if (!ref.hash.empty() && hash != ref.hash) continue;
                    const std::string hex = hash.compare(0, 7, "sha256:") == 0 ? hash.substr(7) : hash;
                    const pg::Verdict v = pg::check_provenance(shown.provenance, blueprint::program_target(p), hex);
                    if (!v.ok()) {
                        sre.needs_review = true;
                        sre.target = blueprint::program_target(p);
                        sre.sha256 = hex;
                        sre.info = build_foreign_review_info(shown, p, fp.piece, hash, /*is_ui=*/false);
                        break;
                    }
                }
            }
            if (sre.needs_review) scene_review = &sre;
        }
        if (!scene_review) {
            // Determine whether a scene panel with programs has drawn its first frame yet.
            bool has_programs = false;
            bool scene_drawn = false;
            bool scene_compiled = false;
            std::string refused_msg;
            if (e.view.data.primitive == blueprint::Primitive::scene) {
                for (const blueprint::Program& p : shown.programs) {
                    if (p.panel.value_or("") != lp.id) continue;
                    has_programs = true;
                    const auto ds = draw_statuses.find(p.id);
                    if (ds == draw_statuses.end()) continue;
                    if (ds->second.frames > 0) scene_drawn = true;
                    if (ds->second.state == caliper_draw::DrawState::compiled ||
                        ds->second.state == caliper_draw::DrawState::running)
                        scene_compiled = true;
                    if (ds->second.state == caliper_draw::DrawState::refused && refused_msg.empty())
                        refused_msg = ds->second.error.message.empty() ? ds->second.error.code : ds->second.error.message;
                }
            }
            const bool waiting_first_frame = has_programs && !scene_drawn;
            const bool empty_or_placeholder = is_placeholder_panel(e.view) || waiting_first_frame;
            if (run_prog.is_object() && run_prog.contains("panels") && run_prog["panels"].is_object() &&
                run_prog["panels"].contains(lp.id)) {
                PanelProgress p = panel_progress_from_json(run_prog["panels"][lp.id], run_elapsed, !empty_or_placeholder);
                if (p.active) e.view.progress = std::move(p);
            } else if (run_active && (empty_or_placeholder || run_state == "starting" || run_state == "loading" ||
                                      (run_state == "error" && empty_or_placeholder))) {
                PanelProgress p = panel_progress_from_json(run_prog, run_elapsed, !empty_or_placeholder);
                if (p.active) e.view.progress = std::move(p);
            }
            if (!e.view.progress && waiting_first_frame) {
                PanelProgress p;
                p.active = true;
                if (!refused_msg.empty()) {
                    p.error = true;
                    p.stage = "error";
                    p.label = "Program refused";
                    p.detail = refused_msg;
                } else {
                    p.stage = scene_compiled ? "rendering" : "waiting";
                    p.label = scene_compiled ? "Rendering first frame" : "Waiting for panel data";
                }
                e.view.progress = std::move(p);
            }
        }
        const ImRect r(ImVec2(lp.rect.x, lp.rect.y), ImVec2(lp.rect.right(), lp.rect.bottom()));
        if (r.GetWidth() < 1.0f || r.GetHeight() < 1.0f) return;
        // The band an overlay keeps under the strip, asked before the content.
        const float band = panel_band_for(lp.id, r, e.view.show_title, preview);
        // Each panel in its own child window: its own ids, clipping and
        // scrolling, so ImPlot keeps one plot state per panel.
        ImGui::SetCursorScreenPos(r.Min);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0, 0));
        const std::string child = "##blueprint.panel." + lp.id;
        if (ImGui::BeginChild(child.c_str(), r.GetSize(), ImGuiChildFlags_None,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                                  ImGuiWindowFlags_NoBackground)) {
            ImGui::PopStyleVar(2);
            e.view.blueprint_panel = shown.find_panel(lp.id);
            e.view.instruments = &instruments;
            e.view.live_header = history_ && history_->frame_cursor().live && !blueprint_preview_;
#ifndef __EMSCRIPTEN__
            e.view.defer_ui_header = e.view.data.primitive == blueprint::Primitive::ui;
#endif
            if (e.view.data.primitive == blueprint::Primitive::ui) {
                e.view.ui = [this, &shown,
#ifndef __EMSCRIPTEN__
                             pen, linked, &placements, &pad_last, &drawn_native_pieces,
#endif
                             panel_id = lp.id, panel_preview = e.view.preview, &ui_data = e.view.data.ui,
                             title_strip = e.view.show_title, out_changed, out_cursor_changed, &live_display_budget,
                             &ui_panel_cache_key, &make_panel_ui_frame_input, &apply_panel_output, &live_compiles](
                                const ImRect& content, const BlueprintLook& look) -> bool {
                    const std::string workspace = ui_states_->active_workspace();
                    const caliper_builder::WorkspacePieces& pieces = ui_states_->workspace_pieces_for(workspace);
                    const blueprint::Program* prog = find_ui_program(shown, panel_id, pieces);
                    if (!prog) {
                        ui_states_->hosts.erase(panel_id);
                        ui_states_->piece_scenes.erase(panel_id);
#ifdef __EMSCRIPTEN__
                        ui_states_->slice_feeds.erase(panel_id);
#endif
                        ui_states_->outputs.erase(panel_id);
                        ui_states_->cache.erase(panel_id);
                        return false;
                    }
                    const std::string cache_key = ui_panel_cache_key(*prog, workspace, panel_preview);
                    UiPanelStates::CacheEntry& ce = ui_states_->cache[panel_id];
                    if (ce.key != cache_key) {
                        ce.resolved = resolve_ui_program(shown, *prog, pieces);
                        ce.key = cache_key;
                    }
                    std::unique_ptr<caliper_ui::UiPanelHost>& host = ui_states_->hosts[panel_id];
                    const bool live = ui_states_->live;
                    bool viewer_only = panel_preview;
#ifdef __EMSCRIPTEN__
                    viewer_only = viewer_only || live;
#endif
                    if (!live && !ce.resolved.foreign_review && ce.resolved.refusal.ok() && !ViewLoading::prepare_piece(!host))
                        return true;
                    using Panel = caliper_ui::UiPanelHost;
                    if (!host) host = std::make_unique<Panel>(live ? Panel::Mode::Live : Panel::Mode::Synchronous);
                    auto& provider = ui_states_->provider(panel_id);
                    const float fb_scale =
                        ImGui::GetIO().DisplayFramebufferScale.x > 0.0f ? ImGui::GetIO().DisplayFramebufferScale.x : 1.0f;
#ifdef __EMSCRIPTEN__
                    if (!host->frame_suspended())
#endif
                    provider.set_pixel_scale(fb_scale);
                    host->set_scene_provider(&provider);
                    if (ce.resolved.foreign_review.has_value()) {
                        caliper_ui::UiForeignReviewInfo info = *ce.resolved.foreign_review;
                        info.allow_approve = !viewer_only;
                        host->set_foreign_review(std::move(info));
                    } else if (!ce.resolved.refusal.ok()) {
                        host->set_refused(ce.resolved.program_id, ce.resolved.refusal);
                    } else {
                        caliper_ui::UiFrameLimits lim;
                        lim.quality_frame_ms = caliper_ui::limits::kQualityFrameMs;
                        host->set_piece(ce.resolved.program_id, ce.resolved.piece_hash, ce.resolved.source, lim);
                        if (live && ViewLoading::project()) live_compiles.push_back(panel_id);
                    }
#ifdef __EMSCRIPTEN__
                    // A GPU copy can finish between slices. Collect it for the next draw
                    // before the script reads its input, never after it publishes.
                    if (live && !host->stopped() && !host->frame_suspended())
                        provider.merge_key_masks(&ui_states_->key_spaces.snapshots);
#endif
                    auto input = make_panel_ui_frame_input(
                        panel_id, *prog, ce.resolved, content, viewer_only, ui_data, title_strip);

                    if (caliper_audio::enabled()) {
                        if (!panel_preview &&
                            ui_states_->audio_sync.loaded.has_value() &&
                            ui_states_->audio_sync.loaded->panel_id == panel_id) {
                            const std::string active_slot = ui_states_->audio_sync.loaded->slot;
                            const auto rit = ui_data.raw_sources.find(active_slot);
                            if (rit == ui_data.raw_sources.end() ||
                                !audio_clip_data_from_tensor(rit->second.tensor)) {
                                audio_engine_.pause();
                                audio_engine_.clear_clip();
                                ui_states_->audio_sync.reset();
                            } else {
                                const auto cur_id =
                                    UiPanelStates::make_audio_track_identity(panel_id, active_slot, rit->second);
                                if (cur_id != *ui_states_->audio_sync.loaded) {
                                    audio_engine_.pause();
                                    if (auto clip = audio_clip_data_from_tensor(rit->second.tensor)) {
                                        audio_engine_.set_clip(std::move(clip), /*reset_playhead=*/true);
                                        ui_states_->audio_sync.loaded = cur_id;
                                        if (history_) {
                                            const caliper_builder::CursorState cur = history_->cursor();
                                            ui_states_->audio_sync.cursor_step = cur.live ? cur.latest : cur.step;
                                        }
                                    }
                                }
                            }
                        }
                        if (ui_states_->audio_sync.loaded.has_value() &&
                            ui_states_->audio_sync.loaded->panel_id == panel_id &&
                            input.audio.clips.count(ui_states_->audio_sync.loaded->slot)) {
                            input.audio.active_source = ui_states_->audio_sync.loaded->slot;
                            input.audio.playing = audio_engine_.playing();
                            input.audio.position_s = audio_engine_.position();
                        }
                    }

                    // Scene uniforms use private values until the complete frame is visible.
                    if (!live) provider.set_key_spaces(&input.key_spaces);
                    std::unique_ptr<caliper_builder::ValueStore> preview_values;
                    std::unique_ptr<caliper_builder::StepHistorySource> preview_history;
                    ProgramHost& ph = ui_states_->active_program_host();
                    struct PreviewHooks {
                        caliper_live_views::UiSceneHost* provider;
                        caliper_draw::DrawHost& host;
                        caliper_draw::DrawHost::Evaluate evaluate;
                        void clear() {
                            if (!provider) return;
                            provider->set_pre_render_writes_ex_hook(nullptr);
                            provider->set_pre_render_writes_hook(nullptr);
                            provider->set_before_draw_hook(nullptr);
                            host.set_evaluate(std::move(evaluate));
                            provider = nullptr;
                        }
                        ~PreviewHooks() { clear(); }
                    } preview_hooks{&provider, ph.host, draw_param_values(values_, history_)};
                    provider.set_before_draw_hook([this, panel_id, &preview_values, &preview_history]() {
                        ProgramHost& ph = ui_states_->active_program_host();
                        give_program_cursor(ph, preview_history ? preview_history.get() : history_);
                        sync_program_pick(ph, panel_id, preview_values ? preview_values.get() : values_);
                    });
                    if (!panel_preview) {
                        provider.set_pre_render_writes_ex_hook(
                            [this, &shown, panel_id, &preview_values, &preview_history,
                             stamped_sources = caliper::source_gate(input.bound_sources).step.has_value()](
                                const std::string&,
                                const std::vector<caliper_ui::UiStateWrite>& sws,
                                const std::vector<caliper_ui::UiPickWrite>& pws,
                                const std::vector<caliper_ui::UiHoverWrite>&,
                                const std::vector<caliper_ui::UiCursorWrite>& cws) {
                                ProgramHost& ph = ui_states_->active_program_host();
                                preview_values = values_ ? values_->clone() : nullptr;
                                preview_history = history_ ? history_->copy() : nullptr;
                                if (preview_values) {
                                    apply_ui_state_writes(&shown, sws, preview_values.get(), nullptr);
                                    auto preview_spaces = ui_states_->key_spaces;
                                    for (const auto& pw : pws) {
                                        std::vector<std::string> cleared_panels;
                                        preview_spaces.apply_pick_write(panel_id, pw, &cleared_panels);
                                        apply_ui_pick_write(ph, panel_id, pw, preview_values.get(), nullptr, cleared_panels, &shown);
                                    }
                                    ph.host.set_evaluate(draw_param_values(preview_values.get(), preview_history.get()));
                                }
                                // Stamped UI data belongs to the input cursor. Commit its cursor write
                                // after this whole frame, or the scene would advance before the labels.
                                if (preview_history && !stamped_sources)
                                    apply_ui_cursor_writes(ph, cws, preview_history.get(), preview_values.get(), nullptr);
                            });
                    } else {
                        provider.set_pre_render_writes_ex_hook(nullptr);
                    }
                    provider.set_pre_render_writes_hook(nullptr);

                    give_program_cursor(ui_states_->active_program_host(), history_);
                    caliper_ui::UiPanelDrawOutput out;
#ifndef __EMSCRIPTEN__
                    if (linked && pen->bindings.programs.at(panel_id) == prog->id) {
                        auto& place = placements[panel_id];
                        place.current = pen->current;
                        place.intake = [this, pen, stamp = input.states.value("stamp_digit", -1)](
                                           const auto& frame, auto& result) {
                            pen->intake(frame, result, stamp, values_);
                        };
                        place.controls = [this, pen](auto& frame, const auto* visible) {
                            pen->prepare(frame, true, values_);
                            if (visible && frame.panel_id == pen->bindings.evidence &&
                                visible->states.contains("target_class")) {
                                frame.states["target_class"] = visible->states.at("target_class");
                                frame.props["stroke"]["target_version"] = visible->props.at("stroke").at("target_version");
                            }
                        };
                        // An early pad has no vote from its siblings yet. Keep ink
                        // independent and use the visible prediction for a fresh draw.
                        place.draw_previous = panel_id == pen->bindings.pad && pen->current != pen->wanted &&
                                              (!pad_last || !pen->ready(placements));
                        out = caliper_ui::UiLivePanel::draw_linked(*host, content.Min, content.Max,
                                                                  input, to_ui_look(look), place, &live_display_budget);
                        if (!out.error.ok()) pen->fail(panel_id);
                    } else
#endif
                    {
                        out = host->draw(content.Min, content.Max, input, to_ui_look(look), false,
                                         live ? &live_display_budget : nullptr);
                    }
#ifdef __EMSCRIPTEN__
                    if (live) {
                        auto& feeds = ui_states_->slice_feeds.at(panel_id);
                        if (host->frame_suspended()) {
                            if (!feeds.pinned) {
                                for (const auto& panel : shown.panels)
                                    sync_program_pick(ph, panel.id, preview_values ? preview_values.get() : values_);
                                feeds.pin(shown, ph.host, source_);
                            }
                        } else {
                            feeds.unpin();
                        }
                    }
#endif
                    if (!live) provider.set_key_spaces(nullptr);
                    preview_hooks.clear();
                    give_program_cursor(ph, history_);
                    if (preview_values) {
                        for (const auto& panel : shown.panels) sync_program_pick(ph, panel.id, values_);
                    }

                    if (ce.resolved.foreign_review.has_value()) {
                        for (const auto& w : out.widgets) {
                            if (w.label == "Approve piece") {
                                ui_states_->foreign_approve_rects[panel_id] = ImRect(
                                    ImVec2(w.rect[0], w.rect[1]), ImVec2(w.rect[0] + w.rect[2], w.rect[1] + w.rect[3]));
                            }
                        }
                        if (out.foreign_approved && !viewer_only && !ce.resolved.piece_hash_hex.empty()) {
                            ui_states_->pending_foreign_approvals.push_back(
                                ForeignPieceApproval{blueprint::program_target(*prog), ce.resolved.piece_hash_hex});
                        }
                    }
                    apply_panel_output(panel_id, prog->id, ui_data, input, out, panel_preview,
                                       out_changed, out_cursor_changed);
                    ui_states_->outputs[panel_id] = std::move(out);
#ifndef __EMSCRIPTEN__
                    drawn_native_pieces.insert(panel_id);
#endif
                    return true;
                };
            }
            const float fb_scale =
                ImGui::GetIO().DisplayFramebufferScale.x > 0.0f ? ImGui::GetIO().DisplayFramebufferScale.x : 1.0f;
            ui_states_->scene_host.set_pixel_scale(fb_scale);
            e.view.scene_provider = &ui_states_->scene_host;
            const bool stock = e.view.data.primitive != blueprint::Primitive::ui;
            if (stock) {
                ui_states_->scene_host.merge_key_masks(&ui_states_->key_spaces.snapshots);
                e.view.key_spaces = &ui_states_->key_spaces.snapshots;
                e.view.points_key_space.clear();
                for (const char* slot : {"positions", "x", "y"}) {
                    const auto binding = e.panel.bind.find(slot);
                    if (binding != e.panel.bind.end() && !binding->second.bindings.empty()) {
                        e.view.points_key_space = blueprint_root_source_id(shown, binding->second.bindings.front());
                        break;
                    }
                }
                ui_states_->scene_host.set_key_spaces(e.view.key_spaces);
            }
            // The panel's draw reports its answer to the stored state: a wait without a frame, a kept
            // frame while newer data is pending, or else a complete frame or an explicit state.
            const ViewLoading::Reports reported = ViewLoading::reports();
            e.view.command_notice = {};
            if (const auto refusal = ui_states_->command_refusal(lp.id)) {
                const auto& [command, error] = *refusal;
                e.view.command_notice = {PanelStateKind::error, command + " was refused",
                                         error.message.empty() ? error.code : error.message};
            }
            BlueprintPanelFrame f = draw_blueprint_panel(e.view, r, L, textures_, band, header_right_);
            ui_states_->drawn_notices[lp.id] = f.notice;
#ifndef __EMSCRIPTEN__
            if (f.ui_header_deferred) {
                auto* list = ImGui::GetWindowDrawList();
                if (ui_states_->live) {
                    deferred_ui_info.push_back({list, f.header_text, ImGui::GetCurrentWindow()->ClipRect,
                                                lp.id, e.view.data.title, e.view.data.info, e.view.live_header});
                } else {
                    const auto* output = drawn_native_pieces.count(lp.id) ? &ui_states_->outputs.at(lp.id) : nullptr;
                    const auto fresh = e.view.live_header && !e.view.held_sources
                        ? caliper_alive::query_panel_header_freshness(lp.id) : std::nullopt;
                    draw_ui_panel_header(list, f.header_text, L, e.view.data.title, e.view.data.info, output, fresh);
                }
            }
#else
            // The browser's held mark keeps the existing immediate title path.
            if (e.view.data.primitive == blueprint::Primitive::ui && f.header.GetHeight() > 0.0f && !f.header_has_notice)
                if (const auto uo = ui_panel_output(lp.id); uo && uo->held_mark && !uo->running)
                    draw_held_title_mark(ImGui::GetWindowDrawList(), f.header_text, e.view.data.title,
                                         displayed_ui_step(&*uo), uo->held_stage, L);
#endif
            if (stock) ui_states_->scene_host.set_key_spaces(nullptr);
            e.view.key_spaces = nullptr;
            e.view.scene_provider = nullptr;
            e.view.ui = nullptr;
            ui_states_->last_draw_links.panel_rects[lp.id] = f.rect;
            ui_states_->last_draw_links.panel_content_rects[lp.id] = f.content;
            const bool ui_already_reviewing =
                e.view.data.primitive == blueprint::Primitive::ui &&
                ui_states_->foreign_approve_rects.count(lp.id) != 0;
            if (scene_review && !ui_already_reviewing && f.content.GetWidth() >= 8.0f && f.content.GetHeight() >= 8.0f) {
                caliper_ui::UiForeignReviewInfo info = scene_review->info;
                info.allow_approve = !e.view.preview;
#ifdef __EMSCRIPTEN__
                if (ui_states_->live) info.allow_approve = false;
#endif
                std::vector<caliper_ui::UiWidgetRect> review_widgets;
                const bool approved = caliper_ui::draw_ui_foreign_review_card(
                    f.content.Min, f.content.Max, info, to_ui_look(L), &review_widgets);
                for (const auto& w : review_widgets) {
                    if (w.label == "Approve piece") {
                        ui_states_->foreign_approve_rects[lp.id] = ImRect(
                            ImVec2(w.rect[0], w.rect[1]), ImVec2(w.rect[0] + w.rect[2], w.rect[1] + w.rect[3]));
                    }
                }
                if (approved && info.allow_approve && !scene_review->sha256.empty()) {
                    ui_states_->pending_foreign_approvals.push_back(
                        ForeignPieceApproval{scene_review->target, scene_review->sha256});
                }
            }
            const ViewLoading::Reports now = ViewLoading::reports();
#ifndef __EMSCRIPTEN__
            const auto placement = placements.find(lp.id);
            if (placement == placements.end() || !placement->second.active())
#endif
                note_panel(lp.id, now.waits != reported.waits ? PanelAnswer::waiting :
                                  now.holds != reported.holds ? PanelAnswer::held : PanelAnswer::answered);
            if (e.view.blueprint_panel) draw_panel_overlays(*e.view.blueprint_panel, f.content, L, instruments);   // blueprint_annotations.h
            if (const auto slow = slow_panels_.find(lp.id); slow != slow_panels_.end())   // program.slow_pass
                caliper_ui::draw_ui_slow_frame_mark(f.content.Min, f.content.Max, slow->second, to_ui_look(L),
                                                    ImGui::GetWindowDrawList());
            if (e.view.added) {
                // A panel the preview adds: a dashed bronze frame inside its rectangle.
                ImDrawList* pdl = ImGui::GetWindowDrawList();
                const float dash = std::round(6.0f * L.text_scale), gap = std::round(4.0f * L.text_scale);
                const float x0 = r.Min.x + 0.5f, y0 = r.Min.y + 0.5f, x1 = r.Max.x - 0.5f, y1 = r.Max.y - 0.5f;
                for (float x = x0; x < x1; x += dash + gap) {
                    const float xe = std::min(x + dash, x1);
                    pdl->AddLine(ImVec2(x, y0), ImVec2(xe, y0), L.accent);
                    pdl->AddLine(ImVec2(x, y1), ImVec2(xe, y1), L.accent);
                }
                for (float y = y0; y < y1; y += dash + gap) {
                    const float ye = std::min(y + dash, y1);
                    pdl->AddLine(ImVec2(x0, y), ImVec2(x0, ye), L.accent);
                    pdl->AddLine(ImVec2(x1, y), ImVec2(x1, ye), L.accent);
                }
            }
            if (overlay_) overlay_(f);
        } else {
            ImGui::PopStyleVar(2);
        }
        ImGui::EndChild();
    };

    // Pass 1: draw UI piece panels first so same-frame state, pick, and cursor writes reach
    // sibling scene/data panels regardless of layout order.
    auto mark_non_ui_stale = [&](bool cursor_changed) {
        for (auto& [id, e] : entries_) {
            if (e.panel.primitive == blueprint::Primitive::ui) continue;
            if (!layout_.find(id) && e.panel.primitive != blueprint::Primitive::scene) continue;
            if (e.generation == 0 &&
                (!e.panel.options.references.empty() || !e.panel.entities.empty() ||
                 (cursor_changed && panel_uses_live_source(e.panel)))) {
                e.stale = true;
            }
        }
    };
    if (shortcuts_changed || transport_keys_changed) {
        mark_non_ui_stale(transport_keys_changed);
        update_only(&layout_);
    }

    const ImGuiIO& io = ImGui::GetIO();
    const bool valid_mouse = ImGui::IsMousePosValid(&io.MousePos);
    bool any_mouse_down = false;
    bool any_mouse_clicked = false;
    bool any_mouse_released = false;
    bool any_mouse_prev_down = false;
    for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
        any_mouse_down |= io.MouseDown[button];
        any_mouse_clicked |= io.MouseClicked[button];
        any_mouse_released |= io.MouseReleased[button];
        any_mouse_prev_down |= io.MouseDownDurationPrev[button] >= 0.0f;
    }
    const bool drag_hold = any_mouse_down || any_mouse_clicked || any_mouse_released;
    const bool continuing_drag = drag_hold && any_mouse_prev_down;
    auto rect_contains_mouse = [&](const BlueprintRect& br) -> bool {
        if (!valid_mouse) return false;
        return io.MousePos.x >= br.x && io.MousePos.x <= br.right() &&
               io.MousePos.y >= br.y && io.MousePos.y <= br.bottom();
    };

    ImGuiContext& context = *ImGui::GetCurrentContext();
    auto ui_panel_for_input = [&](const caliper_ui::UiPieceInput* target) -> std::string {
        if (!target) return {};
        for (const auto& panel : layout_.panels) {
            const auto it = ui_states_->hosts.find(panel.id);
            if (it != ui_states_->hosts.end() && it->second && &it->second->piece_input() == target)
                return panel.id;
        }
        return {};
    };
    const auto* popup = caliper_ui::UiPieceInput::popup_owner(context);
    const auto* owner = caliper_ui::UiPieceInput::pointer_owner(context);
    const std::string popup_panel = (popup && owner == popup) ? ui_panel_for_input(owner) : std::string{};
    const std::string wheel_panel = ui_panel_for_input(caliper_ui::UiPieceInput::wheel_owner(context));
    const std::string keyboard_panel = ui_panel_for_input(caliper_ui::UiPieceInput::keyboard_owner(context));
    const bool host_pending_ui_input =
        caliper_ui::UiPieceInput::has_pending_input(context, /*include_queued_batches=*/false);
    const bool has_wheel_input = !wheel_panel.empty() || io.MouseWheel != 0.0f || io.MouseWheelH != 0.0f;
    const bool has_keyboard_input =
        caliper_ui::UiPieceInput::has_pending_keyboard_input(context, /*include_queued_batches=*/false) &&
        !drag_hold && !has_wheel_input;

    // If the pointer is inside a control leaf (or dragging/releasing one), run controls in Pass 0 so
    // control edits update every UI and non-UI panel on the same frame.
    const bool holding_ui_panel = continuing_drag && !ui_states_->last_interacted_ui_panel.empty();
    bool pointer_in_control = continuing_drag && ui_states_->last_interacted_control;
    if (!pointer_in_control && !holding_ui_panel && !popup && wheel_panel.empty()) {
        for (const auto& lp : layout_.panels) {
            if (lp.control && rect_contains_mouse(lp.rect)) {
                pointer_in_control = true;
                ui_states_->last_interacted_control = true;
                ui_states_->last_interacted_ui_panel.clear();
                break;
            }
        }
        if (!pointer_in_control && !drag_hold) {
            ui_states_->last_interacted_control = false;
        }
    }
    const std::map<std::string, caliper_draw::DrawStatus> empty_statuses;
    if (pointer_in_control) {
        bool ctrl_changed = false;
        bool ctrl_cursor_changed = false;
        for (const auto& lp : layout_.panels) {
            if (!lp.control) continue;
            draw_layout_panel(lp, empty_statuses, &ctrl_changed, &ctrl_cursor_changed);
        }
        if (ctrl_changed || ctrl_cursor_changed) {
            mark_non_ui_stale(ctrl_cursor_changed);
            update_only(&layout_);
        }
    }

#ifndef __EMSCRIPTEN__
    if (ui_states_->stroke) {
        pen = &*ui_states_->stroke;
        const auto stopped = [&](const auto& id) {
            const auto* host = ui_panel_host(id);
            return host && host->stopped();
        };
        if (pen->begin(instruments.sources, ui_states_snapshot(shown, values_).value("square_size", 6),
                       ui_states_->can_evaluate, stopped(pen->bindings.pad), stopped(pen->bindings.evidence),
                       ImGui::GetIO().DeltaTime)) {
            for (auto& [id, host] : ui_states_->hosts)
                if (host && pen->bindings.programs.count(id)) caliper_ui::UiLivePanel::cancel_actions(*host);
        }
    }
#endif

    std::vector<std::size_t> ui_indices;
    for (std::size_t i = 0; i < layout_.panels.size(); ++i) {
        if (is_ui_panel(layout_.panels[i])) ui_indices.push_back(i);
    }
    const auto panel_has_queued_action = [&](std::size_t idx) {
        const auto* host = ui_panel_host(layout_.panels[idx].id);
        if (!host) return false;
#ifdef __EMSCRIPTEN__
        if (host->frame_suspended()) return false;
#else
        if (host->busy()) return false;
#endif
        return host->piece_input().has_queued_action_batch();
    };
#ifndef __EMSCRIPTEN__
    const auto panel_has_ready_or_queued = [&](std::size_t idx) {
        const auto* host = ui_panel_host(layout_.panels[idx].id);
        return host &&
               (host->has_ready_live_frame() || (!host->busy() && host->piece_input().has_queued_action_batch()));
    };
#endif
    const bool mouse_moved = io.MouseDelta.x != 0.0f || io.MouseDelta.y != 0.0f;

    // Prioritize whichever UI panel owns the active drag, popup, wheel, keyboard input,
    // hovered pointer, or idle queued action batch so bidirectional UI-to-UI state/pick/cursor
    // links always propagate on the same frame.
    std::string priority_ui_panel;
    [[maybe_unused]] bool priority_has_active_input = false;
    if (holding_ui_panel) {
        priority_ui_panel = ui_states_->last_interacted_ui_panel;
        priority_has_active_input = !priority_ui_panel.empty();
    } else if (!popup_panel.empty()) {
        priority_ui_panel = popup_panel;
        ui_states_->last_interacted_ui_panel = popup_panel;
        priority_has_active_input = true;
    } else if (!wheel_panel.empty()) {
        priority_ui_panel = wheel_panel;
        priority_has_active_input = true;
    } else if (!popup && !keyboard_panel.empty() && has_keyboard_input) {
        priority_ui_panel = keyboard_panel;
        priority_has_active_input = true;
    } else {
        std::string hovered_ui_panel;
        if (!pointer_in_control && !popup) {
            for (std::size_t idx : ui_indices) {
                if (rect_contains_mouse(layout_.panels[idx].rect)) {
                    hovered_ui_panel = layout_.panels[idx].id;
                    ui_states_->last_interacted_ui_panel = hovered_ui_panel;
                    break;
                }
            }
            if (!drag_hold && hovered_ui_panel.empty()) {
                ui_states_->last_interacted_ui_panel.clear();
            }
        }
        if (!hovered_ui_panel.empty() && (drag_hold || mouse_moved || host_pending_ui_input)) {
            priority_ui_panel = hovered_ui_panel;
            priority_has_active_input = true;
        } else {
            for (std::size_t idx : ui_indices) {
                if (panel_has_queued_action(idx)) {
                    priority_ui_panel = layout_.panels[idx].id;
                    priority_has_active_input = true;
                    break;
                }
            }
            if (priority_ui_panel.empty() && !hovered_ui_panel.empty()) {
                priority_ui_panel = hovered_ui_panel;
            }
        }
    }
    if (!priority_ui_panel.empty() && ui_indices.size() > 1) {
        for (std::size_t pos = 1; pos < ui_indices.size(); ++pos) {
            if (layout_.panels[ui_indices[pos]].id == priority_ui_panel) {
                std::rotate(ui_indices.begin(), ui_indices.begin() + static_cast<std::ptrdiff_t>(pos),
                            ui_indices.begin() + static_cast<std::ptrdiff_t>(pos + 1));
                break;
            }
        }
    }
#ifndef __EMSCRIPTEN__
    const bool has_priority_input = !priority_ui_panel.empty() && priority_has_active_input;
    const bool defer_first_kick = has_priority_input || host_pending_ui_input;
    if (ui_states_->live && ui_indices.size() > 1) {
        const std::size_t ready_start = has_priority_input ? 1 : 0;
        std::stable_partition(
            ui_indices.begin() + static_cast<std::ptrdiff_t>(ready_start),
            ui_indices.end(),
            panel_has_ready_or_queued);
    }

    if (pen && pen->current != pen->wanted && !ui_indices.empty()) {
        const auto& pad = pen->bindings.pad;
        const auto* host = ui_panel_host(pad);
        const bool priority_action = priority_ui_panel == pad &&
            (any_mouse_clicked || any_mouse_released || has_keyboard_input || has_wheel_input || !popup_panel.empty());
        // Service a completed draw or an action in priority order. Only a fresh
        // prediction needs all the other anchors first. Motion alone must not delay it.
        if (!priority_action && (!host || (!host->busy() && !host->has_ready_live_frame() &&
                                          !host->piece_input().has_queued_action_batch()))) {
            std::stable_partition(ui_indices.begin(), ui_indices.end(), [&](auto index) {
                return layout_.panels[index].id != pad;
            });
        }
        pad_last = layout_.panels[ui_indices.back()].id == pad;
    }
#endif

    // Clear any stale implicit hover owned by a UI panel that no longer holds the pointer
    // (or active drag) so hover-leave reaches every sibling panel on the exact same frame.
    const std::vector<std::string> stale_hover_owners = ui_states_->key_spaces.clear_stale_implicit_hovers(
        [&](const std::string& owner_id) -> bool {
            if (ui_states_->live) {
                const auto* host = ui_panel_host(owner_id);
                if (!host || host->stopped()) return false;
            }
            if (holding_ui_panel && ui_states_->last_interacted_ui_panel == owner_id)
                return true;
            if (popup)
                return !popup_panel.empty() && popup_panel == owner_id;
            for (std::size_t idx : ui_indices) {
                if (layout_.panels[idx].id == owner_id)
                    return rect_contains_mouse(layout_.panels[idx].rect);
            }
            return false;
        });
    bool needs_update = !stale_hover_owners.empty();
    for (const std::string& owner : stale_hover_owners) {
        ui_states_->last_hovered.erase(owner);
        ui_states_->last_draw_links.ui_writers.push_back(owner);
    }
#ifndef __EMSCRIPTEN__
    // Pre-dispatch idle live UI panels so multiple workers overlap on the same display frame
    // while sharing one kQualityFrameMs display-frame wait budget.
    const auto kick_live_ui_panels = [&](std::size_t from) {
        if (!ui_states_->live || from + 1 >= ui_indices.size()) return;
        if (blueprint_preview_ || shown.provenance.foreign) return;
        if (run_state == "starting" || run_state == "loading") return;
        ImGuiWindow* parent_window = context.CurrentWindow;
        if (!parent_window || parent_window->Hidden || parent_window->SkipItems ||
            parent_window->Collapsed || context.Style.Alpha <= 0.0f) {
            return;
        }
        const std::string workspace = ui_states_->active_workspace();
        const caliper_builder::WorkspacePieces& pieces = ui_states_->workspace_pieces_for(workspace);
        const float fb_scale =
            ImGui::GetIO().DisplayFramebufferScale.x > 0.0f ? ImGui::GetIO().DisplayFramebufferScale.x : 1.0f;
        const caliper_ui::UiLookColors ui_look = to_ui_look(L);
        for (std::size_t j = from; j < ui_indices.size(); ++j) {
            const BlueprintLayoutPanel& lp = layout_.panels[ui_indices[j]];
            if (lp.control || previews_.count(lp.id) != 0) continue;
            const auto it = entries_.find(lp.id);
            if (it == entries_.end()) continue;
            const Entry& e = it->second;
            if (e.view.data.primitive != blueprint::Primitive::ui || !e.view.data.state.ready() ||
                is_placeholder_panel(e.view))
                continue;
            const ImRect r(ImVec2(lp.rect.x, lp.rect.y), ImVec2(lp.rect.right(), lp.rect.bottom()));
            if (r.GetWidth() < 1.0f || r.GetHeight() < 1.0f) continue;
            ImRect panel_clip = r;
            panel_clip.ClipWith(parent_window->ClipRect);
            if (panel_clip.GetWidth() <= 0.0f || panel_clip.GetHeight() <= 0.0f) continue;
            const auto host_it = ui_states_->hosts.find(lp.id);
            if (host_it == ui_states_->hosts.end() || !host_it->second) continue;
            const blueprint::Program* prog = find_ui_program(shown, lp.id, pieces);
            if (!prog || !prog->piece) continue;
            if (pen && pen->bindings.programs.count(lp.id)) {
                if (lp.id == pen->bindings.pad || pen->bindings.programs.at(lp.id) != prog->id) continue;
                const auto* prior = caliper_ui::UiLivePanel::linked_frame(*host_it->second, context.FrameCount - 1);
                if (!prior || prior->run != displayed_run || prior->source_revision != pen->current) continue;
            }
            const std::string cache_key = ui_panel_cache_key(*prog, workspace, /*panel_preview=*/false);
            const auto ce_it = ui_states_->cache.find(lp.id);
            if (ce_it == ui_states_->cache.end() || ce_it->second.key != cache_key) continue;
            const ResolvedUiProgram& resolved = ce_it->second.resolved;
            if (resolved.foreign_review.has_value() || !resolved.refusal.ok()) continue;
            const bool title_strip = !lp.tab;
            const float band = panel_band_for(lp.id, r, title_strip, /*preview=*/false);
            const ImRect content =
                blueprint_panel_bands(r, L, title_strip, band, blueprint::Primitive::ui).content;
            if (content.GetWidth() < 8.0f || content.GetHeight() < 8.0f) continue;
            auto& provider = ui_states_->provider(lp.id);
            provider.set_pixel_scale(fb_scale);
            host_it->second->set_scene_provider(&provider);
            auto input = make_panel_ui_frame_input(
                lp.id, *prog, resolved, content, /*viewer_only=*/false, e.view.data.ui, title_strip);
            host_it->second->kick_live(content.Min, content.Max, input, ui_look);
        }
    };
    const auto has_ready_live_from = [&](std::size_t start) {
        if (!ui_states_->live) return false;
        for (std::size_t j = start; j < ui_indices.size(); ++j) {
            if (panel_has_ready_or_queued(ui_indices[j])) return true;
        }
        return false;
    };
    bool kicked_siblings = false;
    if (!defer_first_kick && !has_ready_live_from(0)) {
        kick_live_ui_panels(0);
        kicked_siblings = true;
    }
#endif
    bool pending_cursor_changed = false;
    for (std::size_t k = 0; k < ui_indices.size(); ++k) {
#ifndef __EMSCRIPTEN__
        if (!kicked_siblings && (!defer_first_kick || k > 0) && !has_ready_live_from(k)) {
            kick_live_ui_panels(k);
            kicked_siblings = true;
        }
#endif
        bool panel_changed = false;
        bool panel_cursor_changed = false;
        const std::string& pid = layout_.panels[ui_indices[k]].id;
        draw_layout_panel(layout_.panels[ui_indices[k]], empty_statuses, &panel_changed, &panel_cursor_changed);
        if (panel_changed || panel_cursor_changed) {
            ui_states_->last_draw_links.ui_writers.push_back(pid);
            needs_update = true;
            pending_cursor_changed = pending_cursor_changed || panel_cursor_changed;
            if (k + 1 < ui_indices.size()) {
                mark_non_ui_stale(pending_cursor_changed);
                update_only(&layout_);
                needs_update = false;
                pending_cursor_changed = false;
            }
        }
#ifndef __EMSCRIPTEN__
        if (!kicked_siblings && k + 1 < ui_indices.size() && !has_ready_live_from(k + 1)) {
            kick_live_ui_panels(k + 1);
            kicked_siblings = true;
        }
#endif
    }
#ifndef __EMSCRIPTEN__
    if (pen) {
        // Intake closes after every visible child has had its normal service
        // pass. No replay, hit data or ordinary write changes before the vote.
        const bool valid = pen->same_cursor(history_->cursor());
        const bool followed = valid && apply_ui_cursor_writes(ui_states_->active_program_host(), pen->follow,
                                                             history_, values_, events_);
        pending_cursor_changed |= followed;
        needs_update |= followed;
        if (valid) pen->accept_input(followed);
        else {
            pen->invalidated = true;
            pen->writes.clear();
        }
        pen->stage(placements, instruments.sources);
        auto apply = [&](const auto& writes) {
            if (values_) needs_update |= apply_ui_state_writes(&shown, writes, values_, events_);
            else for (const auto& write : writes) ui_states_->pending_writes.push_back(write);
        };
        apply(pen->writes);
        bool pending = false;
        // Stage all anchors first. Re-read display inputs after each earlier
        // writer, in the same order in which the children received input.
        for (auto index : ui_indices) {
            const auto& lp = layout_.panels[index];
            const auto& id = lp.id;
            auto it = placements.find(id);
            if (it == placements.end() || !it->second.active()) continue;
            auto& place = it->second;
            pending |= place.pending();
            auto& out = ui_states_->outputs.at(id);
            const auto& program = pen->bindings.programs.at(id);
            caliper_ui::UiFrameInput now;
            if (place.publishing()) {
                now = make_panel_ui_frame_input(id, *shown.find_program(program), ui_states_->cache.at(id).resolved,
                    ui_states_->last_draw_links.panel_content_rects.at(id), false, entries_.at(id).view.data.ui, !lp.tab);
            }
            place.commit(out, now);
            note_panel(id, out.published ? PanelAnswer::answered :
                           out.kept_last_good_frame ? PanelAnswer::held : PanelAnswer::waiting);
            if (!out.published) continue;
            bool changed = false;
            apply_panel_output(id, program, entries_.at(id).view.data.ui, now, out, /*panel_preview=*/false,
                               &changed, &pending_cursor_changed);
            if (changed) {
                ui_states_->last_draw_links.ui_writers.push_back(id);
                needs_update = true;
            }
        }
        if (!pending && pen->same_cursor(history_->cursor()) && history_->cursor().live) {
            for (const auto& [id, place] : placements) {
                if (!ui_states_->outputs.at(id).published) continue;
                if (auto request = pen->submit(id))
                    ui_states_->pending_commands.push_back({id, pen->bindings.programs.at(id),
                        std::move(request->command), std::move(request->receipt)});
            }
        }
        if (ui_states_->can_evaluate) {
            const auto state = ui_states_snapshot(shown, values_);
            std::vector<caliper_ui::UiStateWrite> status;
            const bool updating = pen->updating() || pen->current != pen->wanted;
            if (state.value("draw_evaluation", "") != pen->work_id())
                status.push_back({"draw_evaluation", pen->work_id()});
            if (state.value("draw_updating", false) != updating)
                status.push_back({"draw_updating", updating});
            apply(status);
        }
    }
#endif
    if (needs_update) {
        mark_non_ui_stale(pending_cursor_changed);
        update_only(&layout_);
    }

#ifndef __EMSCRIPTEN__
    for (const auto& header : deferred_ui_info) {
        const auto it = ui_states_->outputs.find(header.panel);
        const auto* output = drawn_native_pieces.count(header.panel) && it != ui_states_->outputs.end()
            ? &it->second : nullptr;
        header.list->PushClipRect(header.clip.Min, header.clip.Max);
        const auto fresh = header.live ? displayed_ui_header(header.panel, output) : std::nullopt;
        draw_ui_panel_header(header.list, header.strip, L, header.title, header.info, output, fresh);
        header.list->PopClipRect();
    }
#endif
    for (const auto& t : layout_.tabs) draw_tabs(t, L, drawn_native_pieces);

    // Pass 2: draw all non-UI panels (and controls when not already drawn in Pass 0)
    // with updated values, cursor, and resolved data.
    const auto draw_statuses = !shown.programs.empty() ? ui_states_->active_program_host().host.status()
                                                       : std::map<std::string, caliper_draw::DrawStatus>{};
    for (const auto& lp : layout_.panels) {
        if (is_ui_panel(lp)) continue;
        if (lp.control && pointer_in_control) continue;
        draw_layout_panel(lp, draw_statuses, nullptr, nullptr);
    }
    for (const auto& [panel, entry] : scenes_->entities)
        if (entry->view) entry->view->refresh_key_colors();
    ui_states_->scene_host.flush_key_masks();
    std::int64_t compiled = 0;
    std::int64_t eligible = 0;
    for (const auto& panel : live_compiles) {
        if (const auto* host = ui_panel_host(panel)) {
            if (const auto ready = host->compiled()) {
                ++eligible;
                if (*ready) ++compiled;
            }
        }
    }
    ViewLoading::note_live_ui_pieces(compiled, eligible);
    if (any_mouse_released && !any_mouse_down) {
        ui_states_->last_interacted_control = false;
        ui_states_->last_interacted_ui_panel.clear();
    }
    open_page();
}

struct OffscreenUiSession::Impl {
    const blueprint::Blueprint& blueprint;
    std::string panel_id;
    const PreparedUi& ui_data;
    caliper_builder::ValueStore* values = nullptr;
    caliper_builder::StepHistorySource* history = nullptr;
    const blueprint::Program* prog = nullptr;
    ResolvedUiProgram resolved;
    std::uint64_t frame_counter = 0;
    caliper_ui::UiPanelDrawOutput last_output;

    // Declared in strict reverse destruction order:
    // ui_host -> scene_host (owned SceneViews) -> draw_host -> gfx.
    std::unique_ptr<caliper_gfx::Backend> gfx;
    std::unique_ptr<caliper_draw::DrawHost> draw_host;
    bool live = false;
    caliper_live_views::UiSceneHost scene_host;
    std::map<std::string, std::unique_ptr<caliper_live_views::UiSceneHost>> piece_scenes;
    caliper_ui::UiPanelHost ui_host;

    Impl(const blueprint::Blueprint& bp,
         std::string pid,
         const PreparedUi& data,
         caliper_builder::ValueStore* vals,
         caliper_builder::StepHistorySource* hist,
         const BlueprintRuntime::SceneLayer& open_scene_layer,
         std::string workspace_override)
        : blueprint(bp), panel_id(std::move(pid)), ui_data(data), values(vals), history(hist) {
        const std::string workspace = workspace_override.empty() ? current_program_workspace() : workspace_override;
        const std::unique_ptr<caliper_builder::WorkspacePieces> pieces = workspace_pieces(workspace);
        prog = find_ui_program(blueprint, panel_id, *pieces);
        if (!prog) return;
        resolved = resolve_ui_program(blueprint, *prog, *pieces);

        draw_host = std::make_unique<caliper_draw::DrawHost>();
        draw_host->set_resolver([workspace](const blueprint::Blueprint& s, const blueprint::Program& program,
                                            blueprint::Piece* out) {
            caliper_draw::Verdict v;
            if (!program.piece) {
                v.code = caliper_builder::programs::kPieceMissing;
                v.message = "The program " + program.id + " pins no piece.";
                return v;
            }
            caliper_builder::FoundPiece f = caliper_builder::resolve_blueprint_pin(
                caliper_builder::PieceLibrary::builtin(), *workspace_pieces(workspace), s, *program.piece);
            if (f.error) {
                v.code = f.error.code;
                v.message = f.error.message;
                v.where = "piece";
                return v;
            }
            *out = std::move(f.piece);
            return v;
        });
        if (values) {
            draw_host->set_evaluate([vals = values](const blueprint::Reference& r) { return vals->value(r); });
        }
        if (history) {
            draw_host->set_resources(
                [hist = history, held = std::make_shared<std::shared_ptr<const std::vector<std::uint8_t>>>()](
                    const std::string& program, const std::string& resource, std::int64_t cursor,
                    caliper_draw::ResourceVersion* out, std::uint64_t* epoch) {
                    const std::optional<caliper_builder::ResourceVersion> v =
                        hist->resource_at(program + "/" + resource, cursor);
                    if (!v || !v->bytes || !out) return false;
                    *held = v->bytes;
                    out->resource = resource;
                    out->step = v->step;
                    out->serial = v->serial;
                    out->count = v->count;
                    out->width = v->width;
                    out->height = v->height;
                    out->format = v->format;
                    out->elements = v->elements;
                    out->owner = *held;
                    out->bytes = (*held)->data();
                    out->size = (*held)->size();
                    if (epoch) *epoch = 0;
                    return true;
                });
            draw_host->set_resource_history(draw_resource_history(history));
            const caliper_builder::CursorState c = history->cursor();
            draw_host->set_cursor({c.step, c.latest, c.live, 0});
        }
        draw_host->reconcile(blueprint);

        caliper_gfx::Backend* backend = nullptr;
        const caliper_gfx::ProgramDesc* programs = nullptr;
        if (open_scene_layer && open_scene_layer(&gfx, &backend, &programs, nullptr)) {
            scene_host.set_backend(backend, programs);
            scene_host.set_draw_feed_resolver([this](const std::string& pid_req) {
                return draw_host ? draw_host->feed(pid_req) : nullptr;
            });
        }

        ui_host.set_scene_provider(&scene_host);
        if (resolved.foreign_review.has_value()) {
            caliper_ui::UiForeignReviewInfo info = *resolved.foreign_review;
            info.allow_approve = false;
            ui_host.set_foreign_review(std::move(info));
        } else if (!resolved.refusal.ok()) {
            ui_host.set_refused(resolved.program_id, resolved.refusal);
        } else {
            caliper_ui::UiFrameLimits lim;
            lim.quality_frame_ms = caliper_ui::limits::kQualityFrameMs;
            ui_host.set_piece(resolved.program_id, resolved.piece_hash, resolved.source, lim);
        }
    }

    ~Impl() {
        scene_host.reset();
        draw_host.reset();
        gfx.reset();
    }
};

OffscreenUiSession::OffscreenUiSession(
    const blueprint::Blueprint& blueprint,
    const std::string& panel_id,
    const PreparedUi& ui_data,
    caliper_builder::ValueStore* values,
    caliper_builder::StepHistorySource* history,
    const BlueprintRuntime::SceneLayer& open_scene_layer,
    std::string workspace)
    : impl_(std::make_unique<Impl>(blueprint, panel_id, ui_data, values, history, open_scene_layer,
                                   std::move(workspace))) {}

OffscreenUiSession::~OffscreenUiSession() = default;

bool OffscreenUiSession::draw(const ImRect& content, const BlueprintLook& look) {
    if (!impl_ || !impl_->prog) return false;
    const float fb_scale =
        ImGui::GetIO().DisplayFramebufferScale.x > 0.0f ? ImGui::GetIO().DisplayFramebufferScale.x : 1.0f;
    impl_->scene_host.set_pixel_scale(fb_scale);
    const caliper_ui::UiFrameInput input = build_ui_frame_input(
        impl_->blueprint, impl_->panel_id, *impl_->prog, impl_->resolved, content, ++impl_->frame_counter,
        /*viewer_only=*/true, impl_->values, impl_->history, impl_->ui_data);
    impl_->last_output = impl_->ui_host.draw(content.Min, content.Max, input, to_ui_look(look));
    return true;
}

const caliper_ui::UiPanelDrawOutput& OffscreenUiSession::last_output() const {
    static const caliper_ui::UiPanelDrawOutput kEmpty;
    return impl_ ? impl_->last_output : kEmpty;
}

double OffscreenUiSession::frame_ms_cap() const {
    if (!impl_ || !impl_->prog || !impl_->resolved.declared_frame_ms.has_value() ||
        *impl_->resolved.declared_frame_ms <= 0.0) {
        return caliper_ui::limits::kQualityFrameMs;
    }
    return std::min(caliper_ui::limits::kQualityFrameMs, *impl_->resolved.declared_frame_ms);
}

bool OffscreenUiSession::has_program() const {
    return impl_ && impl_->prog != nullptr;
}

std::size_t OffscreenUiSession::collect_garbage() {
    return impl_ ? impl_->ui_host.collect_garbage() : 0;
}

std::size_t OffscreenUiSession::current_memory_bytes() const {
    return impl_ ? impl_->ui_host.current_memory_bytes() : 0;
}

std::size_t OffscreenUiSession::peak_memory_bytes() const {
    return impl_ ? impl_->ui_host.peak_memory_bytes() : 0;
}

}  // namespace caliper_host
