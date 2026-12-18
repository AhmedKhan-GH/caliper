// Each primitive drawn into an offscreen canvas with known data and read
// back, checked by image properties that do not depend on exact pixels; the
// states; the whole runtime over a blueprint with tabs, previews and overlays; and
// the textures' lifetimes. Test suite "gpu": the ctest entry
// caliper_blueprint_runtime_gpu. Without a GPU each case says it is skipped.
#include "pages/load_progress.h"
#include "../../../caliper_codes.gen.h"
#include "pages/view_loading.h"
#include "pages/loading_run.h"
#include "../../env_gen.h"
#include "ui_piece/ui_imgui.h"
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"

#include "export_service.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include "blueprint_test_canvas.h"
#include "blueprint_test_data.h"

#include <doctest/doctest.h>

#include <imgui_internal.h>
#include <implot.h>
#include <implot3d.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace caliper_host;
using namespace blueprint_test;
using caliper_builder::DType;

namespace {

const char* kTensor = "[[source]]\nid = \"w\"\ncatalog = \"tensor:w\"";
const char* kMetrics = "[[source]]\nid = \"m\"\ncatalog = \"table:run\"";

struct Drawn {
    Image img;
    BlueprintPanelFrame frame;
    BlueprintLook look;
};

// One panel over the whole canvas, as panel.render draws it.
Drawn draw_one(const blueprint::Blueprint& s, const PanelData& d, int w = 640, int h = 400) {
    Drawn out;
    BlueprintOffscreen* c = canvas();
    if (!c) return out;
    BlueprintColorKey key;
    key.reset(s);
    BlueprintPanelView view;
    view.data = prepare_panel(s, s.panels[0], d);
    view.key = &key;
    out.look = c->look();
    out.img = render(w, h, [&](const ImRect& area) { out.frame = draw_blueprint_panel(view, area, c->look(), c->textures()); });
    c->with_context([&] { c->textures().release(view.texture); });
    // CALIPER_BLUEPRINT_TEST_DUMP=<folder> keeps each image, to look at.
    if (const char* dir = std::getenv(caliper_env::kBlueprintTestDump); dir && *dir && !out.img.px.empty()) {
        static int n = 0;
        export_write_png_atomic(std::string(dir) + "/draw-" + std::to_string(n++) + "-" + s.panels[0].id + ".png",
                                out.img.px.data(), (uint32_t)w, (uint32_t)h);
    }
    return out;
}

// The content's rectangle in whole pixels.
struct Box {
    int x0, y0, x1, y1;
};
Box content(const Drawn& d) {
    return {(int)d.frame.content.Min.x, (int)d.frame.content.Min.y, (int)d.frame.content.Max.x, (int)d.frame.content.Max.y};
}

void append_utf8_cp(std::string& out, unsigned int cp) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

caliper_ui::UiLookColors blueprint_to_ui_look(const BlueprintLook& l) {
    caliper_ui::UiLookColors out;
    out.ui_font = l.ui;
    out.mono_font = l.mono;
    out.ui_size = l.ui_size;
    out.small_size = l.small_size;
    out.mono_size = l.mono_size;
    out.text_scale = l.text_scale;
    out.ground = l.ground;
    out.deep = l.deep;
    out.plate = l.plate;
    out.plate_hover = l.plate_hover;
    out.rule = l.rule;
    out.rule_faint = l.rule_faint;
    out.text = l.text;
    out.secondary = l.secondary;
    out.faint = l.faint;
    out.accent = l.accent;
    out.line = l.line;
    out.flat_point = l.flat_point;
    return out;
}

struct HeadlessDrawUi {
    ImGuiContext* prev_imgui = nullptr;
    ImPlotContext* prev_plot = nullptr;
    ImPlot3DContext* prev_plot3d = nullptr;
    ImGuiContext* ctx = nullptr;
    ImPlotContext* plot = nullptr;
    ImPlot3DContext* plot3d = nullptr;
    ImFontAtlas* shared_atlas = nullptr;
    bool owns_atlas = false;
    bool owns_fonts = false;
    BlueprintLook look;
    std::unique_ptr<BlueprintTextures> textures;

    explicit HeadlessDrawUi(float width = 640.0f, float height = 400.0f) {
        prev_imgui = ImGui::GetCurrentContext();
        prev_plot = ImPlot::GetCurrentContext();
        prev_plot3d = ImPlot3D::GetCurrentContext();
        ImFontAtlas* shared = sternbild::fonts().ok() ? sternbild::fonts().ui->OwnerAtlas : nullptr;
        shared_atlas = shared;
        owns_atlas = (shared == nullptr);
        ctx = ImGui::CreateContext(shared);
        ImGui::SetCurrentContext(ctx);
        plot = ImPlot::CreateContext();
        ImPlot::SetCurrentContext(plot);
        plot3d = ImPlot3D::CreateContext();
        ImPlot3D::SetCurrentContext(plot3d);
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;
        io.DisplaySize = ImVec2(width, height);
        io.DeltaTime = 1.0f / 60.0f;
        if (!shared) {
            sternbild::FontPaths paths = sternbild::default_font_paths();
            paths.display_font.clear();
            owns_fonts = sternbild::load_fonts(paths);
        } else if (sternbild::fonts().ui) {
            io.FontDefault = sternbild::fonts().ui;
        }
        sternbild::apply_style();
        look = sternbild::fonts().ok() ? house_blueprint_look() : BlueprintLook{};
        textures = std::make_unique<BlueprintTextures>();
        frame([](const ImRect&) {});
    }

    ~HeadlessDrawUi() {
        ImGui::SetCurrentContext(ctx);
        ImPlot::SetCurrentContext(plot);
        ImPlot3D::SetCurrentContext(plot3d);
        textures.reset();
        ImPlot3D::DestroyContext(plot3d);
        ImPlot::DestroyContext(plot);
        if (owns_fonts) sternbild::release_fonts();
        ImGui::DestroyContext(ctx);
        ImGui::SetCurrentContext(prev_imgui);
        ImPlot::SetCurrentContext(prev_plot);
        ImPlot3D::SetCurrentContext(prev_plot3d);
    }

    HeadlessDrawUi(const HeadlessDrawUi&) = delete;
    HeadlessDrawUi& operator=(const HeadlessDrawUi&) = delete;

    void frame(const std::function<void(const ImRect&)>& inside) {
        ImGui::SetCurrentContext(ctx);
        ImPlot::SetCurrentContext(plot);
        ImPlot3D::SetCurrentContext(plot3d);
        textures->collect();
        ImGui::NewFrame();
        const ImVec2 sz = ImGui::GetIO().DisplaySize;
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(sz);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::Begin("##headless_blueprint_draw", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::PopStyleVar(2);
        inside(ImRect(ImVec2(0.0f, 0.0f), sz));
        ImGui::End();
        ImGui::Render();
        for (ImTextureData* tex : ImGui::GetPlatformIO().Textures) {
            const bool is_shared_gpu = !owns_atlas && shared_atlas && shared_atlas->TexList.contains(tex);
            if (is_shared_gpu) continue;
            if (tex->Status == ImTextureStatus_WantCreate ||
                tex->Status == ImTextureStatus_WantUpdates) {
                if (tex->TexID == ImTextureID_Invalid)
                    tex->SetTexID(static_cast<ImTextureID>(reinterpret_cast<std::uintptr_t>(tex)));
                tex->SetStatus(ImTextureStatus_OK);
            } else if (tex->Status == ImTextureStatus_WantDestroy) {
                tex->SetTexID(ImTextureID_Invalid);
                tex->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    }
};

// Counts distinct active loading/progress bars inside `region` by grouping solid
// progress-bar fill/activity quads per (ImDrawList, merged y-band). Because
// `draw_load_surface` draws into the panel window and `draw_progress_overlay`
// opens its own `##panel_progress` child CmdList, any stacked duplicate bar
// always counts as 2 even when vertical coordinates overlap.
int count_loading_bars_in_rect(const ImDrawData* dd, const ImRect& region, const BlueprintLook& look) {
    if (!dd) return 0;
    const ImU32 histogram_col = ImGui::GetColorU32(ImGuiCol_PlotHistogram);
    const float max_bar_h = region.GetHeight() * 0.5f;
    int total_bars = 0;
    for (const ImDrawList* list : dd->CmdLists) {
        if (!list) continue;
        std::vector<std::pair<float, float>> y_bands;
        for (const ImDrawCmd& cmd : list->CmdBuffer) {
            if (cmd.UserCallback != nullptr || cmd.ElemCount < 6) continue;
            const ImDrawVert* vtx = list->VtxBuffer.Data + cmd.VtxOffset;
            const unsigned int max_vtx =
                static_cast<unsigned int>(list->VtxBuffer.Size) > cmd.VtxOffset
                    ? static_cast<unsigned int>(list->VtxBuffer.Size) - cmd.VtxOffset
                    : 0u;
            const unsigned int end = cmd.IdxOffset + cmd.ElemCount;
            for (unsigned int i = cmd.IdxOffset; i + 5 < end;) {
                const ImDrawIdx* idx = list->IdxBuffer.Data + i;
                if (idx[0] != idx[3] || idx[2] != idx[4]) {
                    i += 3;
                    continue;
                }
                i += 6;
                if (idx[0] >= max_vtx || idx[1] >= max_vtx || idx[2] >= max_vtx || idx[5] >= max_vtx)
                    continue;
                const ImDrawVert& v0 = vtx[idx[0]];
                const ImDrawVert& v1 = vtx[idx[1]];
                const ImDrawVert& v2 = vtx[idx[2]];
                const ImDrawVert& v3 = vtx[idx[5]];
                // Solid white-pixel quads share one UV coordinate across all four vertices.
                if (std::fabs(v1.uv.x - v0.uv.x) > 1e-6f || std::fabs(v2.uv.x - v0.uv.x) > 1e-6f ||
                    std::fabs(v3.uv.x - v0.uv.x) > 1e-6f || std::fabs(v1.uv.y - v0.uv.y) > 1e-6f ||
                    std::fabs(v2.uv.y - v0.uv.y) > 1e-6f || std::fabs(v3.uv.y - v0.uv.y) > 1e-6f)
                    continue;
                if (v1.col != v0.col || v2.col != v0.col || v3.col != v0.col) continue;
                const float x0 = std::max(std::min({v0.pos.x, v1.pos.x, v2.pos.x, v3.pos.x}), cmd.ClipRect.x);
                const float x1 = std::min(std::max({v0.pos.x, v1.pos.x, v2.pos.x, v3.pos.x}), cmd.ClipRect.z);
                const float y0 = std::max(std::min({v0.pos.y, v1.pos.y, v2.pos.y, v3.pos.y}), cmd.ClipRect.y);
                const float y1 = std::min(std::max({v0.pos.y, v1.pos.y, v2.pos.y, v3.pos.y}), cmd.ClipRect.w);
                if (x1 <= x0 || y1 <= y0) continue;
                if (x0 < region.Min.x - 1.0f || x1 > region.Max.x + 1.0f ||
                    y0 < region.Min.y - 1.0f || y1 > region.Max.y + 1.0f)
                    continue;
                const float w = x1 - x0;
                const float h = y1 - y0;
                if (w < 24.0f || h >= max_bar_h) continue;
                const ImU32 col = v0.col;
                const bool is_load_bar =
                    (col == look.accent || col == sternbild::col::bronze) && h >= 4.0f && h <= 10.0f;
                const bool is_recompute_bar =
                    col == sternbild::col::status_wait && h >= 2.0f && h <= 6.0f;
                const bool is_widget_bar =
                    col == histogram_col && h >= 10.0f && h <= 32.0f;
                if (is_load_bar || is_recompute_bar || is_widget_bar)
                    y_bands.emplace_back(y0, y1);
            }
        }
        std::sort(y_bands.begin(), y_bands.end());
        float band_end = -1e9f;
        bool have_band = false;
        for (const auto& band : y_bands) {
            if (!have_band || band.first > band_end + 8.0f) {
                ++total_bars;
                band_end = band.second;
                have_band = true;
            } else {
                band_end = std::max(band_end, band.second);
            }
        }
    }
    return total_bars;
}

std::string extract_text_in_rect(const ImDrawData* dd, const ImRect& region, const BlueprintLook& look) {
    if (!dd) return {};
    ImFont* fallback_font = ImGui::GetFont() ? ImGui::GetFont() : ImGui::GetDefaultFont();
    ImFont* ui_font = look.ui ? look.ui : fallback_font;
    ImFont* mono_font = look.mono ? look.mono : ui_font;
    std::vector<std::pair<ImFontBaked*, float>> bakes;
    auto add_bake = [&](ImFont* font, float size) {
        if (!font || size <= 0.0f) return;
        ImFontBaked* baked = font->GetFontBaked(size);
        if (!baked) return;
        for (const auto& entry : bakes)
            if (entry.first == baked) return;
        bakes.emplace_back(baked, size);
    };
    add_bake(ui_font, look.ui_size);
    add_bake(ui_font, look.small_size);
    add_bake(mono_font, look.mono_size);
    add_bake(mono_font, std::max(10.0f, look.mono_size - 1.0f));
    if (ImGui::GetFontSize() > 0.0f) add_bake(fallback_font, ImGui::GetFontSize());

    struct RenderedGlyph {
        unsigned int codepoint = 0;
        float y_origin = 0.0f;
        float pen_x_start = 0.0f;
        float pen_x_end = 0.0f;
        float space_advance = 0.0f;
    };
    std::vector<RenderedGlyph> glyphs;
    for (const ImDrawList* list : dd->CmdLists) {
        if (!list) continue;
        for (const ImDrawCmd& cmd : list->CmdBuffer) {
            if (cmd.UserCallback != nullptr || cmd.ElemCount < 6) continue;
            const ImDrawVert* vtx = list->VtxBuffer.Data + cmd.VtxOffset;
            const unsigned int max_vtx =
                static_cast<unsigned int>(list->VtxBuffer.Size) > cmd.VtxOffset
                    ? static_cast<unsigned int>(list->VtxBuffer.Size) - cmd.VtxOffset
                    : 0u;
            const unsigned int end = cmd.IdxOffset + cmd.ElemCount;
            for (unsigned int i = cmd.IdxOffset; i + 5 < end;) {
                const ImDrawIdx* idx = list->IdxBuffer.Data + i;
                if (idx[0] != idx[3] || idx[2] != idx[4]) {
                    i += 3;
                    continue;
                }
                i += 6;
                if (idx[0] >= max_vtx || idx[1] >= max_vtx || idx[2] >= max_vtx || idx[5] >= max_vtx)
                    continue;
                const ImDrawVert& v0 = vtx[idx[0]];
                const ImDrawVert& v1 = vtx[idx[1]];
                const ImDrawVert& v2 = vtx[idx[2]];
                const ImDrawVert& v3 = vtx[idx[5]];
                const float u0 = v0.uv.x;
                const float v0_uv = v0.uv.y;
                const float u1 = v2.uv.x;
                const float v1_uv = v2.uv.y;
                if (!(u1 > u0) || !(v1_uv > v0_uv)) continue;
                if ((u1 - u0) > 0.9f && (v1_uv - v0_uv) > 0.9f) continue;
                if (std::fabs(v0.uv.x - v3.uv.x) > 1e-5f || std::fabs(v1.uv.x - v2.uv.x) > 1e-5f ||
                    std::fabs(v0.uv.y - v1.uv.y) > 1e-5f || std::fabs(v2.uv.y - v3.uv.y) > 1e-5f)
                    continue;
                const float cx = 0.5f * (v0.pos.x + v2.pos.x);
                const float cy = 0.5f * (v0.pos.y + v2.pos.y);
                if (!region.Contains(ImVec2(cx, cy))) continue;
                if (cx < cmd.ClipRect.x || cx > cmd.ClipRect.z || cy < cmd.ClipRect.y || cy > cmd.ClipRect.w)
                    continue;
                bool matched = false;
                for (const auto& entry : bakes) {
                    ImFontBaked* baked = entry.first;
                    const float bake_size = entry.second;
                    for (int gi = 0; gi < baked->Glyphs.Size; ++gi) {
                        const ImFontGlyph& g = baked->Glyphs[gi];
                        if (!g.Visible || !(g.U1 > g.U0) || !(g.V1 > g.V0)) continue;
                        if (u0 >= g.U0 - 1e-5f && u1 <= g.U1 + 1e-5f &&
                            v0_uv >= g.V0 - 1e-5f && v1_uv <= g.V1 + 1e-5f) {
                            const float scale = bake_size / baked->Size;
                            const float dx_clip = ((u0 - g.U0) / (g.U1 - g.U0)) * (g.X1 - g.X0) * scale;
                            const float dy_clip = ((v0_uv - g.V0) / (g.V1 - g.V0)) * (g.Y1 - g.Y0) * scale;
                            const float pen_x = (v0.pos.x - dx_clip) - g.X0 * scale;
                            glyphs.push_back(RenderedGlyph{
                                g.Codepoint,
                                (v0.pos.y - dy_clip) - g.Y0 * scale,
                                pen_x,
                                pen_x + g.AdvanceX * scale,
                                baked->GetCharAdvance(' ') * scale,
                            });
                            matched = true;
                            break;
                        }
                    }
                    if (matched) break;
                }
            }
        }
    }
    if (glyphs.empty()) return {};
    std::sort(glyphs.begin(), glyphs.end(), [](const RenderedGlyph& a, const RenderedGlyph& b) {
        if (std::fabs(a.y_origin - b.y_origin) > 2.0f) return a.y_origin < b.y_origin;
        return a.pen_x_start < b.pen_x_start;
    });
    struct Bucket {
        float y_origin = 0.0f;
        std::vector<RenderedGlyph> items;
    };
    std::vector<Bucket> buckets;
    for (const RenderedGlyph& g : glyphs) {
        if (buckets.empty() || std::fabs(g.y_origin - buckets.back().y_origin) > 2.0f) {
            buckets.push_back(Bucket{g.y_origin, {g}});
        } else {
            buckets.back().items.push_back(g);
        }
    }
    std::string out;
    for (Bucket& b : buckets) {
        std::sort(b.items.begin(), b.items.end(),
                  [](const RenderedGlyph& a, const RenderedGlyph& c) { return a.pen_x_start < c.pen_x_start; });
        if (!out.empty()) out.push_back('\n');
        const RenderedGlyph* prev = nullptr;
        for (const RenderedGlyph& cur : b.items) {
            if (prev && cur.codepoint == prev->codepoint && std::fabs(cur.pen_x_start - prev->pen_x_start) < 1.0f)
                continue;
            if (prev && cur.space_advance > 0.0f && (cur.pen_x_start - prev->pen_x_end) >= 0.4f * cur.space_advance)
                out.push_back(' ');
            append_utf8_cp(out, cur.codepoint);
            prev = &cur;
        }
    }
    return out;
}

}  // namespace

TEST_CASE("blueprint panel title text leaves room for Remove panel") {
    HeadlessDrawUi ui;
    BlueprintPanelView view;
    view.data.id = "evidence";
    view.data.title = "Stroke Evidence";
    view.data.info = "Evaluation";
    view.data.primitive = blueprint::Primitive::ui;
    view.ui = [](const ImRect&, const BlueprintLook&) { return true; };
    view.defer_ui_header = true;
    const auto remove_left = [](const BlueprintPanelFrame& frame) {
        return frame.header.Max.x - frame.header.GetHeight();
    };

    ui.frame([&](const ImRect& area) {
        const auto open = draw_blueprint_panel(view, area, ui.look, *ui.textures);
        const auto removable = draw_blueprint_panel(view, area, ui.look, *ui.textures, 0.0f, remove_left);
        REQUIRE(removable.header.GetHeight() > 0.0f);
        CHECK(open.header_text.Max.x == open.header.Max.x);
        CHECK(removable.header.Max.x == open.header.Max.x);
        CHECK(removable.header_text.Max.x == remove_left(removable));
        CHECK(removable.ui_header_deferred);
        CHECK(removable.content.Max.x == open.content.Max.x);
        CHECK(removable.content.Min.y == open.content.Min.y);
    });

    ui.frame([&](const ImRect& area) {
        const ImRect compact(area.Min, ImVec2(area.Min.x + 1.0f, area.Max.y));
        view.command_notice = {PanelStateKind::error, "Evaluation refused", {}};
        const auto frame = draw_blueprint_panel(view, compact, ui.look, *ui.textures, 0.0f, remove_left);
        CHECK(frame.header_text.GetWidth() == 0.0f);
        CHECK(frame.header_has_notice);
        CHECK_FALSE(frame.ui_header_deferred);
    });

    BlueprintPanelFrame notice;
    ui.frame([&](const ImRect& area) {
        notice = draw_blueprint_panel(view, area, ui.look, *ui.textures, 0.0f, remove_left);
    });
    CHECK(notice.notice.find("Evaluation refused") != std::string::npos);
    CHECK_FALSE(notice.ui_header_deferred);
    const ImRect button(ImVec2(remove_left(notice), notice.header.Min.y), notice.header.Max);
    CHECK(extract_text_in_rect(ImGui::GetDrawData(), button, ui.look).empty());

    view.show_title = false;
    ui.frame([&](const ImRect& area) {
        bool asked_about_strip = false;
        const auto tab = draw_blueprint_panel(view, area, ui.look, *ui.textures, 0.0f,
            [&](const BlueprintPanelFrame& frame) {
                asked_about_strip = true;
                return remove_left(frame);
            });
        CHECK_FALSE(asked_about_strip);
        CHECK(tab.header.GetHeight() == 0.0f);
        CHECK_FALSE(tab.header_has_notice);
    });
}

#ifndef __EMSCRIPTEN__
TEST_CASE("native held titles preserve the complete shown step in a compact strip") {
    HeadlessDrawUi ui;
    BlueprintPanelView view;
    view.data.id = "evidence";
    view.data.title = "Stroke Evidence With A Long Title";
    view.data.primitive = blueprint::Primitive::ui;
    view.defer_ui_header = true;
    view.ui = [](const ImRect&, const BlueprintLook&) { return true; };

    caliper_ui::UiPanelDrawOutput out;
    out.held_mark = true;
    out.kept_last_good_frame = true;
    out.shown_step = 19;
    out.held_stage = {caliper::LoadStageId::frame, "Previous"};

    enum class Width { title_competes, step_only, step_cannot_fit };
    auto draw = [&](Width width) {
        BlueprintPanelFrame frame;
        ui.frame([&](const ImRect& area) {
            const auto& look = ui.look;
            ImFont* mono = look.mono ? look.mono : ImGui::GetFont();
            const float step_w = mono->CalcTextSizeA(look.mono_size, std::numeric_limits<float>::max(), 0.0f, "Step 19").x;
            const float pad = std::round(8.0f * look.text_scale);
            const float dot = std::round(3.0f * look.text_scale);
            const float strip = blueprint_panel_strip_height(look, true, area.GetHeight());
            float room = step_w + 4.0f * pad + 2.0f * dot + std::round(14.0f * look.text_scale);
            if (width == Width::step_only) room = step_w + pad;
            if (width == Width::step_cannot_fit) room = step_w - pad;
            const ImRect compact(area.Min, ImVec2(area.Min.x + room + strip, area.Max.y));
            frame = draw_blueprint_panel(view, compact, look, *ui.textures, 0.0f,
                [](const BlueprintPanelFrame& panel) { return panel.header.Max.x - panel.header.GetHeight(); });
            REQUIRE(frame.ui_header_deferred);
            draw_blueprint_held_title(ImGui::GetWindowDrawList(), frame.header_text, view.data.title, out, look);
        });
        const auto* data = ImGui::GetDrawData();
        const ImRect control(ImVec2(frame.header_text.Max.x, frame.header.Min.y), frame.header.Max);
        CHECK(extract_text_in_rect(data, control, ui.look).empty());
        return extract_text_in_rect(data, frame.header_text, ui.look);
    };

    const auto compact = draw(Width::title_competes);
    CHECK(compact.find("Step 19") != std::string::npos);
    CHECK(compact.find(view.data.title) == std::string::npos);
    CHECK(compact.find("Previous") == std::string::npos);

    CHECK(draw(Width::step_only).find("Step 19") != std::string::npos);
    CHECK(draw(Width::step_cannot_fit).find("Step") == std::string::npos);

    out.kept_last_good_frame = false;
    CHECK(draw(Width::title_competes).find("Step") == std::string::npos);
    out.kept_last_good_frame = true;
    out.shown_step.reset();
    CHECK(draw(Width::title_competes).find("Step") == std::string::npos);
}
#endif

TEST_CASE("load progress uses the last duration and keeps measured fill during an unknown wait") {
    using caliper::LoadStageId;
    using caliper::LoadUnits;
    using caliper_host::LoadProgress;
    LoadProgress::Durations last{};
    // Example measurements in seconds. Both stages belong to the same instrument.
    last[static_cast<size_t>(LoadStageId::sources)] = 3;
    last[static_cast<size_t>(LoadStageId::upload)] = 1;
    LoadProgress load(last);
    const LoadProgress::Clock::time_point start{};
    const auto before = load.report({LoadStageId::sources, "Receiving sources", LoadUnits{2, 4}}, start);
    CHECK(before.fill == doctest::Approx(0.375));
    const auto more_sources = load.report({LoadStageId::sources, "Receiving sources", LoadUnits{2, 5}}, start);
    CHECK(more_sources.fill == before.fill);
    auto upload = caliper::LoadStage{LoadStageId::upload, "Uploading to the GPU"};
    load.report(upload, start);
    const auto waiting = load.report(upload, start + std::chrono::seconds(2));
    CHECK(waiting.activity);
    CHECK(waiting.elapsed == 2);
    CHECK(waiting.fill == before.fill);
    const auto now = start + std::chrono::seconds(2);
    const auto scan = load.report({LoadStageId::scan, "Scanning", LoadUnits{3, 4}}, now);
    CHECK(scan.fill == 0.75);
    const auto resumed = load.report({LoadStageId::sources, "Receiving sources", LoadUnits{2, 5}}, now);
    CHECK(resumed.fill == scan.fill);
    CHECK(resumed.activity);
    CHECK(resumed.elapsed == 0);
    LoadProgress cold;
    cold.report({LoadStageId::sources, "Receiving sources", LoadUnits{0, 4}}, start);
    const auto compiled = cold.report({LoadStageId::ui_compile, "Compiling interface", LoadUnits{1, 2}}, start);
    CHECK(compiled.fill == 0.5);
}

TEST_CASE("view loading reports a kept frame, a wait, and Source Unavailable as an answer") {
    caliper::SourceGate gate;
    gate.total = 1;
    gate.missing = "values";
    gate.sources["values"] = caliper::SourceState::pending;
    ViewLoading loading(true, true);
    const ViewLoading::Reports start = ViewLoading::reports();
    // A panel that keeps its frame while the source waits.
    ViewLoading::observe(gate, true);
    CHECK(ViewLoading::reports().holds == start.holds + 1);
    CHECK(ViewLoading::reports().waits == start.waits);
    // A panel with no frame to show, by its sources or by its stage.
    ViewLoading::observe(gate);
    ViewLoading::observe({caliper::LoadStageId::sources, "Receiving sources"});
    CHECK(ViewLoading::reports().waits == start.waits + 2);
    // Source Unavailable is an explicit state: an answer, not a wait.
    gate.unavailable = true;
    ViewLoading::observe(gate);
    CHECK(ViewLoading::reports().waits == start.waits + 2);
    CHECK(ViewLoading::reports().holds == start.holds + 1);
}

TEST_CASE("draw: one loading bar per view across launch, data wait, scan, refine, reconnect, and error") {
    // Reason-line formatting for run stages placed in the loading surface.
    {
        ViewLoading::PanelRunStage rs;
        rs.stage = {caliper::LoadStageId::python, "Starting model process"};
        rs.elapsed_s = 2.2;
        rs.active_run = true;
        CHECK(format_panel_run_reason(rs) == "Starting model process \xC2\xB7 2.2 s");

        rs.elapsed_s = 59.94;
        CHECK(format_panel_run_reason(rs) == "Starting model process \xC2\xB7 59.9 s");

        rs.elapsed_s = 59.96;
        CHECK(format_panel_run_reason(rs) == "Starting model process \xC2\xB7 1m 00s");

        rs.stage = {caliper::LoadStageId::model, "Loading weights", caliper::LoadUnits{1, 3}};
        rs.elapsed_s = 65.0;
        CHECK(format_panel_run_reason(rs) == "Loading weights, 1 of 3 \xC2\xB7 1m 05s");

        rs.stage = {caliper::LoadStageId::data, "Attribution batches (10/20)", caliper::LoadUnits{10, 20}};
        rs.elapsed_s = 3.5;
        CHECK(format_panel_run_reason(rs) == "Attribution batches (10/20) \xC2\xB7 3.5 s");

        rs.stage = {caliper::LoadStageId::data, "Working", {}, "Custom detail"};
        rs.elapsed_s = -1.0;
        CHECK(format_panel_run_reason(rs) == "Custom detail");
    }

    HeadlessDrawUi ui(640.0f, 400.0f);
    const bool has_house_fonts = sternbild::fonts().ok();
    const std::string expected_launch_reason = has_house_fonts
        ? std::string("Starting model process \xC2\xB7 2.2 s")
        : std::string("Starting model process");

    auto make_launch_progress = [](bool translucent) {
        PanelProgress p;
        p.active = true;
        p.stage = "starting";
        p.label = "Starting model process";
        p.elapsed_s = 2.2;
        p.translucent = translucent;
        return p;
    };

    auto draw_panel = [&](BlueprintPanelView& view) {
        BlueprintPanelFrame frame;
        ui.frame([&](const ImRect& area) {
            ImGui::PushID(view.data.id.c_str());
            frame = draw_blueprint_panel(view, area, ui.look, *ui.textures);
            ImGui::PopID();
        });
        return frame;
    };

    auto make_ready_series = [](const char* id) {
        BlueprintPanelView view;
        view.data.id = id;
        view.data.title = "Loss";
        view.data.primitive = blueprint::Primitive::series;
        SeriesLine line;
        line.name = "loss";
        line.x = {0.0, 1.0, 2.0};
        line.y = {2.0, 1.0, 0.5};
        view.data.series.lines.push_back(line);
        return view;
    };

    // 1. Launch: Primitive::ui (translucent and opaque), Primitive::series (pending gate,
    //    unavailable pre-attach gate, and waiting state), and Primitive::scene (incomplete feed).
    {
        caliper_ui::UiPanelHost host;
        host.set_piece("launch_ui", "launch_ui", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.text("Ready")
    end,
}
)luau");
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
        caliper_ui::UiFrameInput input;
        input.panel_id = "ui_launch";
        input.bound_sources = {{"loss", "loss", caliper::SourceState::pending, {}}};

        for (const bool translucent : {true, false}) {
            CAPTURE(translucent);
            BlueprintPanelView view;
            view.data.id = translucent ? "ui_launch_t" : "ui_launch_o";
            view.data.title = "Class Separation";
            view.data.primitive = blueprint::Primitive::ui;
            view.progress = make_launch_progress(translucent);
            view.ui = [&](const ImRect& area, const BlueprintLook& look) {
                ++input.frame;
                input.width = area.GetWidth();
                input.height = area.GetHeight();
                host.draw(area.Min, area.Max, input, blueprint_to_ui_look(look));
                return true;
            };
            const BlueprintPanelFrame frame = draw_panel(view);
            const ImDrawData* dd = ImGui::GetDrawData();
            CHECK(count_loading_bars_in_rect(dd, frame.content, ui.look) == 1);
            const std::string text = extract_text_in_rect(dd, frame.content, ui.look);
            CHECK(text.find("View Loading") != std::string::npos);
            CHECK(text.find(expected_launch_reason) != std::string::npos);
            CHECK(text.find("2.2s") == std::string::npos);
            CHECK(text.find('(') == std::string::npos);
        }
    }
    {
        // Stock series with pending source_gate during launch.
        BlueprintPanelView view = make_ready_series("series_launch_pending");
        view.source_gate.total = 2;
        view.source_gate.ready = 0;
        view.source_gate.missing = "loss";
        view.source_gate.sources = {{"loss", caliper::SourceState::pending},
                                    {"acc", caliper::SourceState::pending}};
        view.progress = make_launch_progress(true);
        const BlueprintPanelFrame frame = draw_panel(view);
        const ImDrawData* dd = ImGui::GetDrawData();
        CHECK(count_loading_bars_in_rect(dd, frame.content, ui.look) == 1);
        const std::string text = extract_text_in_rect(dd, frame.content, ui.look);
        CHECK(text.find("View Loading") != std::string::npos);
        CHECK(text.find(expected_launch_reason) != std::string::npos);
        CHECK(text.find("2.2s") == std::string::npos);
        CHECK(text.find('(') == std::string::npos);
    }
    {
        // Stock series with unavailable pre-attach source_gate and PanelStateKind::offline
        // (matching prepare_panel on kResolveUnavailable) during active launch.
        BlueprintPanelView view = make_ready_series("series_launch_preattach");
        view.data.state = {PanelStateKind::offline, "Source offline", "loss"};
        view.source_gate.total = 1;
        view.source_gate.ready = 0;
        view.source_gate.unavailable = true;
        view.source_gate.fault = false;
        view.source_gate.missing = "loss";
        view.source_gate.sources = {{"loss", caliper::SourceState::unavailable}};
        view.progress = make_launch_progress(false);
        const ViewLoading::Reports before = ViewLoading::reports();
        const BlueprintPanelFrame frame = draw_panel(view);
        CHECK(ViewLoading::reports().waits == before.waits + 1);
        const ImDrawData* dd = ImGui::GetDrawData();
        CHECK(count_loading_bars_in_rect(dd, frame.content, ui.look) == 1);
        const std::string text = extract_text_in_rect(dd, frame.content, ui.look);
        CHECK(text.find("View Loading") != std::string::npos);
        CHECK(text.find(expected_launch_reason) != std::string::npos);
        CHECK(text.find("2.2s") == std::string::npos);
        CHECK(text.find('(') == std::string::npos);
    }
    {
        // Stock series in PanelStateKind::waiting during active launch.
        BlueprintPanelView view = make_ready_series("series_launch_waiting");
        view.data.state = {PanelStateKind::waiting, "Waiting for the first frame", ""};
        view.progress = make_launch_progress(true);
        const BlueprintPanelFrame frame = draw_panel(view);
        const ImDrawData* dd = ImGui::GetDrawData();
        CHECK(count_loading_bars_in_rect(dd, frame.content, ui.look) == 1);
        const std::string text = extract_text_in_rect(dd, frame.content, ui.look);
        CHECK(text.find("View Loading") != std::string::npos);
        CHECK(text.find(expected_launch_reason) != std::string::npos);
        CHECK(text.find("2.2s") == std::string::npos);
        CHECK(text.find('(') == std::string::npos);
    }
    {
        // Primitive::scene with incomplete feed calling draw_ui_loading_state during launch.
        for (const bool translucent : {false, true}) {
            CAPTURE(translucent);
            BlueprintPanelView view;
            view.data.id = translucent ? "scene_launch_t" : "scene_launch_o";
            view.data.title = "World";
            view.data.primitive = blueprint::Primitive::scene;
            view.progress = make_launch_progress(translucent);
            view.scene = [&](const ImRect& area) {
                caliper::SourceGate gate;
                gate.total = 2;
                gate.ready = 0;
                gate.missing = "mesh";
                gate.sources = {{"mesh", caliper::SourceState::pending},
                                {"colors", caliper::SourceState::pending}};
                caliper_ui::draw_ui_loading_state(area.Min, area.Max, gate, blueprint_to_ui_look(ui.look));
                return true;
            };
            const BlueprintPanelFrame frame = draw_panel(view);
            const ImDrawData* dd = ImGui::GetDrawData();
            CHECK(count_loading_bars_in_rect(dd, frame.content, ui.look) == 1);
            const std::string text = extract_text_in_rect(dd, frame.content, ui.look);
            CHECK(text.find("View Loading") != std::string::npos);
            CHECK(text.find(expected_launch_reason) != std::string::npos);
            CHECK(text.find("2.2s") == std::string::npos);
            CHECK(text.find('(') == std::string::npos);
        }
    }
    {
        // ViewLoading::project() == true suppresses panel bars and observes the launch stage and gate.
        for (const int mode : {0, 1, 2}) {
            CAPTURE(mode);
            std::optional<caliper::LoadStage> observed;
            bool has_gate = false;
            BlueprintPanelFrame frame;
            ui.frame([&](const ImRect& area) {
                ViewLoading project(true, true);
                if (mode == 0) {
                    BlueprintPanelView view;
                    view.data.id = "proj_ui";
                    view.data.primitive = blueprint::Primitive::ui;
                    view.progress = make_launch_progress(true);
                    view.ui = [&](const ImRect& content_rect, const BlueprintLook& look) {
                        caliper::SourceGate gate;
                        gate.total = 1;
                        gate.missing = "loss";
                        gate.sources = {{"loss", caliper::SourceState::pending}};
                        const caliper::LoadStage waiting{caliper::LoadStageId::frame, "Waiting for the first frame"};
                        caliper_ui::draw_ui_loading_state(
                            content_rect.Min, content_rect.Max, gate, blueprint_to_ui_look(look), &waiting);
                        return true;
                    };
                    ImGui::PushID(view.data.id.c_str());
                    frame = draw_blueprint_panel(view, area, ui.look, *ui.textures);
                    ImGui::PopID();
                } else {
                    BlueprintPanelView view = make_ready_series(mode == 1 ? "proj_series_pending" : "proj_series_pre");
                    if (mode == 2) view.data.state = {PanelStateKind::offline, "Source offline", "loss"};
                    view.source_gate.total = 1;
                    view.source_gate.missing = "loss";
                    view.source_gate.unavailable = (mode == 2);
                    view.source_gate.sources = {
                        {"loss", mode == 2 ? caliper::SourceState::unavailable : caliper::SourceState::pending}};
                    view.progress = make_launch_progress(false);
                    ImGui::PushID(view.data.id.c_str());
                    frame = draw_blueprint_panel(view, area, ui.look, *ui.textures);
                    ImGui::PopID();
                }
                has_gate = (project.gate() != nullptr);
                observed = project.stage();
            });
            CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), frame.content, ui.look) == 0);
            CHECK(has_gate);
            REQUIRE(observed.has_value());
            CHECK(observed->id == caliper::LoadStageId::python);
            CHECK(observed->label == "Starting model process");
        }
        // Without an active launch stage, an unavailable gate keeps project.gate() == nullptr.
        {
            bool has_gate = true;
            std::optional<caliper::LoadStage> observed;
            BlueprintPanelFrame frame;
            ui.frame([&](const ImRect& area) {
                ViewLoading project(true, true);
                BlueprintPanelView view = make_ready_series("proj_series_offline_no_launch");
                view.data.state = {PanelStateKind::offline, "Source offline", "loss"};
                view.source_gate.total = 1;
                view.source_gate.missing = "loss";
                view.source_gate.unavailable = true;
                view.source_gate.sources = {{"loss", caliper::SourceState::unavailable}};
                PanelProgress first_frame;
                first_frame.active = true;
                first_frame.label = "Rendering first frame";
                view.progress = first_frame;
                ImGui::PushID(view.data.id.c_str());
                frame = draw_blueprint_panel(view, area, ui.look, *ui.textures);
                ImGui::PopID();
                has_gate = (project.gate() != nullptr);
                observed = project.stage();
            });
            CHECK_FALSE(has_gate);
            CHECK_FALSE(observed.has_value());
            CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), frame.content, ui.look) == 0);
            CHECK(extract_text_in_rect(ImGui::GetDrawData(), frame.content, ui.look).find("Waiting for Data") !=
                  std::string::npos);
        }
    }

    // 2. Data wait (ready = 1, total = 3, pending) across ui, series, and scene.
    {
        caliper::SourceGate partial;
        partial.ready = 1;
        partial.total = 3;
        partial.missing = "b";
        partial.sources = {{"a", caliper::SourceState::ready},
                           {"b", caliper::SourceState::pending},
                           {"c", caliper::SourceState::pending}};

        {
            caliper_ui::UiPanelHost host;
            host.set_piece("wait_ui", "wait_ui", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.text("Ready")
    end,
}
)luau");
            REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
            caliper_ui::UiFrameInput input;
            input.panel_id = "ui_wait";
            input.bound_sources = {{"a", "a", caliper::SourceState::ready, 1},
                                   {"b", "b", caliper::SourceState::pending, {}},
                                   {"c", "c", caliper::SourceState::pending, {}}};
            BlueprintPanelView view;
            view.data.id = "ui_data_wait";
            view.data.primitive = blueprint::Primitive::ui;
            view.ui = [&](const ImRect& area, const BlueprintLook& look) {
                ++input.frame;
                input.width = area.GetWidth();
                input.height = area.GetHeight();
                host.draw(area.Min, area.Max, input, blueprint_to_ui_look(look));
                return true;
            };
            const BlueprintPanelFrame frame = draw_panel(view);
            const ImDrawData* dd = ImGui::GetDrawData();
            CHECK(count_loading_bars_in_rect(dd, frame.content, ui.look) == 1);
            CHECK(extract_text_in_rect(dd, frame.content, ui.look).find("Receiving sources, 1 of 3") !=
                  std::string::npos);

            view.progress = make_launch_progress(true);
            const BlueprintPanelFrame frame_with_prog = draw_panel(view);
            CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), frame_with_prog.content, ui.look) == 1);
        }
        {
            BlueprintPanelView view = make_ready_series("series_data_wait");
            view.source_gate = partial;
            const BlueprintPanelFrame frame = draw_panel(view);
            CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), frame.content, ui.look) == 1);
        }
        {
            BlueprintPanelView view;
            view.data.id = "scene_data_wait";
            view.data.primitive = blueprint::Primitive::scene;
            view.scene = [&](const ImRect& area) {
                caliper_ui::draw_ui_loading_state(area.Min, area.Max, partial, blueprint_to_ui_look(ui.look));
                return true;
            };
            const BlueprintPanelFrame frame = draw_panel(view);
            CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), frame.content, ui.look) == 1);
        }
    }

    // 3. Scan: initial scan (!kept_last_good_frame) and held-frame scan (draw_ui_recompute_bar)
    //    while PanelProgress is simultaneously active.
    {
        caliper_ui::UiPanelHost host;
        host.set_piece("scan_ui", "scan_ui", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local done = state_typed.int("done", 0)
        local total = state_typed.int("total", 4)
        ui.scan_progress(done, total)
        ui.text("Scanned")
    end,
}
)luau");
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

        caliper_ui::UiFrameInput input;
        input.panel_id = "ui_scan";
        input.step = 10;
        input.cursor.step = 10;
        input.cursor.latest = 10;
        input.cursor.live = true;
        input.bound_sources = {{"src", "src", caliper::SourceState::ready, 10}};
        caliper_ui::UiPanelDrawOutput last_out;

        BlueprintPanelView view;
        view.data.id = "ui_scan_panel";
        view.data.primitive = blueprint::Primitive::ui;
        view.ui = [&](const ImRect& area, const BlueprintLook& look) {
            ++input.frame;
            input.width = area.GetWidth();
            input.height = area.GetHeight();
            last_out = host.draw(area.Min, area.Max, input, blueprint_to_ui_look(look));
            return true;
        };

        // Initial scan before any complete frame exists.
        input.states = {{"done", 1}, {"total", 4}};
        view.progress = make_launch_progress(true);
        const BlueprintPanelFrame initial_scan = draw_panel(view);
        CHECK(last_out.loading);
        CHECK_FALSE(last_out.kept_last_good_frame);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), initial_scan.content, ui.look) == 1);

        // Complete frame settles last_good_frame with 0 bars.
        input.states = {{"done", 4}, {"total", 4}};
        view.progress.reset();
        BlueprintPanelFrame settled;
        for (int attempt = 0; attempt < 4; ++attempt) {
            settled = draw_panel(view);
            if (!last_out.loading) break;
        }
        REQUIRE_FALSE(last_out.loading);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), settled.content, ui.look) == 0);

        // Held-frame scan keeps last_good_frame and draws draw_ui_recompute_bar (1 bar only).
        input.states = {{"done", 2}, {"total", 4}};
        view.progress = make_launch_progress(true);
        const BlueprintPanelFrame held_scan = draw_panel(view);
        CHECK(last_out.loading);
        CHECK(last_out.kept_last_good_frame);
        CHECK(last_out.held_mark);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), held_scan.content, ui.look) == 1);
    }

    // 4. Refine: live Primitive::ui calling ui.progress_bar AND stock Primitive::series with
    //    translucent PanelProgress.
    {
        caliper_ui::UiPanelHost host;
        host.set_piece("refine_ui", "refine_ui", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.progress_bar(0.5, "Refining 2/2...")
    end,
}
)luau");
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

        caliper_ui::UiFrameInput input;
        input.panel_id = "ui_refine";
        caliper_ui::UiPanelDrawOutput last_out;

        PanelProgress refine_prog;
        refine_prog.active = true;
        refine_prog.translucent = true;
        refine_prog.stage = "running";
        refine_prog.label = "Refining 2/2";
        refine_prog.done = 1;
        refine_prog.total = 2;

        BlueprintPanelView view;
        view.data.id = "ui_refine_panel";
        view.data.primitive = blueprint::Primitive::ui;
        view.progress = refine_prog;
        view.ui = [&](const ImRect& area, const BlueprintLook& look) {
            ++input.frame;
            input.width = area.GetWidth();
            input.height = area.GetHeight();
            last_out = host.draw(area.Min, area.Max, input, blueprint_to_ui_look(look));
            return true;
        };
        BlueprintPanelFrame frame;
        for (int attempt = 0; attempt < 3; ++attempt) {
            frame = draw_panel(view);
            CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), frame.content, ui.look) == 1);
            if (!last_out.loading) break;
        }
        REQUIRE_MESSAGE(last_out.error.ok(), last_out.error.message);
        CHECK_FALSE(last_out.loading);
        const bool has_bar_widget = std::any_of(last_out.widgets.begin(), last_out.widgets.end(), [](const auto& w) {
            return w.kind == "progress_bar" && w.label == "Refining 2/2...";
        });
        CHECK(has_bar_widget);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), frame.content, ui.look) == 1);
    }
    {
        // UiPanelHost::Mode::Live runs ImGuiUiBackend::progress_bar on a worker thread off the
        // display thread; both launch before first frame and published ui.progress_bar with active
        // PanelProgress must render 1 loading bar.
        caliper_ui::UiPanelHost live_host(caliper_ui::UiPanelHost::Mode::Live);
        live_host.set_piece("live_refine_ui", "live_refine_ui", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.progress_bar(0.5, "Live refine 1/2")
    end,
}
)luau");

        caliper_ui::UiFrameInput input;
        input.panel_id = "ui_live_refine";
        caliper_ui::UiPanelDrawOutput last_out;

        BlueprintPanelView view;
        view.data.id = "ui_live_panel";
        view.data.title = "Live Panel";
        view.data.primitive = blueprint::Primitive::ui;
        view.progress = make_launch_progress(true);
        view.ui = [&](const ImRect& area, const BlueprintLook& look) {
            ++input.frame;
            input.width = area.GetWidth();
            input.height = area.GetHeight();
            last_out = live_host.draw(area.Min, area.Max, input, blueprint_to_ui_look(look));
            return true;
        };

        // Pre-attach (unavailable) and pending launch before first frame: 1 loading bar each.
        for (const caliper::SourceState src_state :
             {caliper::SourceState::unavailable, caliper::SourceState::pending}) {
            CAPTURE(static_cast<int>(src_state));
            input.bound_sources = {{"loss", "loss", src_state, {}}};
            const BlueprintPanelFrame launch_frame = draw_panel(view);
            const ImDrawData* dd = ImGui::GetDrawData();
            CHECK((src_state == caliper::SourceState::unavailable ? last_out.empty_state : last_out.loading));
            CHECK(count_loading_bars_in_rect(dd, launch_frame.content, ui.look) == 1);
            const std::string text = extract_text_in_rect(dd, launch_frame.content, ui.look);
            CHECK(text.find("View Loading") != std::string::npos);
            CHECK(text.find(expected_launch_reason) != std::string::npos);
            CHECK(text.find("2.2s") == std::string::npos);
            CHECK(text.find('(') == std::string::npos);
        }

        // Source becomes ready; wait for the worker thread to publish ui.progress_bar while
        // non-error PanelProgress remains active.
        input.step = 1;
        input.cursor.step = 1;
        input.cursor.latest = 1;
        input.cursor.live = true;
        input.bound_sources = {{"loss", "loss", caliper::SourceState::ready, 1}};
        PanelProgress live_refine_prog;
        live_refine_prog.active = true;
        live_refine_prog.translucent = true;
        live_refine_prog.stage = "running";
        live_refine_prog.label = "Refining 1/2";
        live_refine_prog.done = 1;
        live_refine_prog.total = 2;
        view.progress = live_refine_prog;

        BlueprintPanelFrame live_frame;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < deadline) {
            live_frame = draw_panel(view);
            CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), live_frame.content, ui.look) == 1);
            if (!last_out.loading && last_out.frames > 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE_MESSAGE(last_out.error.ok(), last_out.error.message);
        REQUIRE_FALSE(last_out.loading);
        REQUIRE(last_out.frames > 0);
        const bool has_live_bar_widget =
            std::any_of(last_out.widgets.begin(), last_out.widgets.end(), [](const auto& w) {
                return w.kind == "progress_bar" && w.label == "Live refine 1/2";
            });
        CHECK(has_live_bar_widget);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), live_frame.content, ui.look) == 1);

        // Opaque non-error PanelProgress over the published Mode::Live frame still renders 1 bar.
        live_refine_prog.translucent = false;
        view.progress = live_refine_prog;
        const BlueprintPanelFrame opaque_live_frame = draw_panel(view);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), opaque_live_frame.content, ui.look) == 1);
    }
    {
        BlueprintPanelView view = make_ready_series("series_refine");
        // Warm up stock panel_series@1 so its first-frame atlas is ready.
        const BlueprintPanelFrame warmed = draw_panel(view);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), warmed.content, ui.look) == 0);

        PanelProgress prog;
        prog.active = true;
        prog.translucent = true;
        prog.stage = "running";
        prog.label = "Refining 1/2";
        prog.done = 1;
        prog.total = 2;
        view.progress = prog;
        const BlueprintPanelFrame frame = draw_panel(view);
        const ImDrawData* dd = ImGui::GetDrawData();
        CHECK(count_loading_bars_in_rect(dd, frame.content, ui.look) == 1);
        CHECK(extract_text_in_rect(dd, frame.content, ui.look).find("Refining 1/2") != std::string::npos);
    }

    // 5. Reconnect: waiting on pending sources (1 bar) and holding last good live frame (0 overlay bars).
    {
        caliper_ui::UiPanelHost host;
        host.set_piece("reconnect_ui", "reconnect_ui", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.text("Live stream")
    end,
}
)luau");
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

        caliper_ui::UiFrameInput input;
        input.panel_id = "ui_reconnect";
        input.bound_sources = {{"stream", "stream", caliper::SourceState::pending, {}}};
        caliper_ui::UiPanelDrawOutput last_out;

        BlueprintPanelView view;
        view.data.id = "ui_reconnect_panel";
        view.data.primitive = blueprint::Primitive::ui;
        view.ui = [&](const ImRect& area, const BlueprintLook& look) {
            ++input.frame;
            input.width = area.GetWidth();
            input.height = area.GetHeight();
            last_out = host.draw(area.Min, area.Max, input, blueprint_to_ui_look(look));
            return true;
        };

        // Waiting on pending source during reconnect without and with PanelProgress.
        const BlueprintPanelFrame waiting_no_prog = draw_panel(view);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), waiting_no_prog.content, ui.look) == 1);
        view.progress = make_launch_progress(true);
        const BlueprintPanelFrame waiting_with_prog = draw_panel(view);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), waiting_with_prog.content, ui.look) == 1);

        // Settle a complete frame at step 5.
        view.progress.reset();
        input.step = 5;
        input.cursor.step = 5;
        input.cursor.latest = 5;
        input.cursor.live = true;
        input.bound_sources = {{"stream", "stream", caliper::SourceState::ready, 5}};
        for (int attempt = 0; attempt < 4; ++attempt) {
            draw_panel(view);
            if (!last_out.loading) break;
        }
        REQUIRE_FALSE(last_out.loading);

        // Source becomes pending during reconnect while holding the last good frame and PanelProgress is active.
        input.bound_sources = {{"stream", "stream", caliper::SourceState::pending, {}}};
        view.progress = make_launch_progress(true);
        const BlueprintPanelFrame held_reconnect = draw_panel(view);
        CHECK(last_out.kept_last_good_frame);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), held_reconnect.content, ui.look) == 0);
    }
    {
        BlueprintPanelView view = make_ready_series("series_reconnect");
        view.source_gate.total = 1;
        view.source_gate.ready = 0;
        view.source_gate.missing = "stream";
        view.source_gate.sources = {{"stream", caliper::SourceState::pending}};
        const BlueprintPanelFrame without_prog = draw_panel(view);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), without_prog.content, ui.look) == 1);
        view.progress = make_launch_progress(true);
        const BlueprintPanelFrame with_prog = draw_panel(view);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), with_prog.content, ui.look) == 1);
    }

    // 6. Error and foreign review: 0 loading bars, error text keeps its place, and non-error
    //    progress overlays never float over error or foreign-review cards.
    {
        PanelProgress err;
        err.active = true;
        err.error = true;
        err.translucent = true;
        err.stage = "error";
        err.label = "Update failed";
        err.detail = "Worker crashed";

        BlueprintPanelView series_err = make_ready_series("series_error_overlay");
        draw_panel(series_err);
        series_err.progress = err;
        const BlueprintPanelFrame sf = draw_panel(series_err);
        CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), sf.content, ui.look) == 0);
        const std::string stext = extract_text_in_rect(ImGui::GetDrawData(), sf.content, ui.look);
        CHECK(stext.find("Update failed") != std::string::npos);
        CHECK(stext.find("Worker crashed") != std::string::npos);

        for (const bool translucent : {true, false}) {
            CAPTURE(translucent);
            caliper_ui::UiPanelHost ok_host;
            ok_host.set_piece("ui_err_overlay", "ui_err_overlay", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.text("Ready")
    end,
}
)luau");
            REQUIRE_MESSAGE(ok_host.diagnostic().ok(), ok_host.diagnostic().message);
            caliper_ui::UiFrameInput input;
            input.panel_id = "ui_err_ov";
            BlueprintPanelView ui_err;
            ui_err.data.id = translucent ? "ui_err_ov_t" : "ui_err_ov_o";
            ui_err.data.primitive = blueprint::Primitive::ui;
            PanelProgress p = err;
            p.translucent = translucent;
            ui_err.progress = p;
            ui_err.ui = [&](const ImRect& area, const BlueprintLook& look) {
                ++input.frame;
                input.width = area.GetWidth();
                input.height = area.GetHeight();
                ok_host.draw(area.Min, area.Max, input, blueprint_to_ui_look(look));
                return true;
            };
            const BlueprintPanelFrame uf = draw_panel(ui_err);
            CHECK(count_loading_bars_in_rect(ImGui::GetDrawData(), uf.content, ui.look) == 0);
            const std::string utext = extract_text_in_rect(ImGui::GetDrawData(), uf.content, ui.look);
            CHECK(utext.find("Update failed") != std::string::npos);
            CHECK(utext.find("Worker crashed") != std::string::npos);
        }
    }
    {
        // UiPanelHost compile error card with non-error PanelProgress active.
        caliper_ui::UiPanelHost broken_host;
        broken_host.set_piece("broken_ui", "broken_ui", "return {{{");
        CHECK_FALSE(broken_host.diagnostic().ok());
        caliper_ui::UiFrameInput input;
        input.panel_id = "ui_broken";
        for (const bool translucent : {true, false}) {
            CAPTURE(translucent);
            BlueprintPanelView view;
            view.data.id = translucent ? "ui_broken_t" : "ui_broken_o";
            view.data.primitive = blueprint::Primitive::ui;
            view.progress = make_launch_progress(translucent);
            view.ui = [&](const ImRect& area, const BlueprintLook& look) {
                ++input.frame;
                input.width = area.GetWidth();
                input.height = area.GetHeight();
                broken_host.draw(area.Min, area.Max, input, blueprint_to_ui_look(look));
                return true;
            };
            const BlueprintPanelFrame frame = draw_panel(view);
            const ImDrawData* dd = ImGui::GetDrawData();
            CHECK(count_loading_bars_in_rect(dd, frame.content, ui.look) == 0);
            const std::string text = extract_text_in_rect(dd, frame.content, ui.look);
            CHECK(text.find("UI piece error") != std::string::npos);
            CHECK(text.find("Starting model process") == std::string::npos);
        }
    }
    {
        // UiPanelHost foreign review card with non-error PanelProgress active.
        caliper_ui::UiPanelHost review_host;
        caliper_ui::UiForeignReviewInfo info;
        info.program_id = "foreign_piece";
        info.origin = "external blueprint";
        info.allow_approve = false;
        review_host.set_foreign_review(std::move(info));
        caliper_ui::UiFrameInput input;
        input.panel_id = "ui_foreign";
        BlueprintPanelView view;
        view.data.id = "ui_foreign_review";
        view.data.primitive = blueprint::Primitive::ui;
        view.progress = make_launch_progress(true);
        view.ui = [&](const ImRect& area, const BlueprintLook& look) {
            ++input.frame;
            input.width = area.GetWidth();
            input.height = area.GetHeight();
            review_host.draw(area.Min, area.Max, input, blueprint_to_ui_look(look));
            return true;
        };
        const BlueprintPanelFrame frame = draw_panel(view);
        const ImDrawData* dd = ImGui::GetDrawData();
        CHECK(count_loading_bars_in_rect(dd, frame.content, ui.look) == 0);
        const std::string text = extract_text_in_rect(dd, frame.content, ui.look);
        CHECK(text.find("Foreign piece requires review") != std::string::npos);
        CHECK(text.find("Starting model process") == std::string::npos);
    }
    {
        // PanelStateKind::error, query_error, mismatch, and too_large keep their error text
        // with 0 loading bars even when non-error PanelProgress (opaque or translucent) is active.
        struct ErrorCase {
            PanelStateKind kind;
            const char* id;
            const char* label;
            const char* detail;
        };
        const ErrorCase cases[] = {
            {PanelStateKind::error, "series_panel_error", "Resolution failed", "source broken"},
            {PanelStateKind::query_error, "series_panel_query_error", "Query error", "timeout"},
            {PanelStateKind::mismatch, "series_panel_mismatch", "Transform error", "bad rank"},
            {PanelStateKind::too_large, "series_panel_too_large", "Data too large", "100M rows"},
        };
        for (const ErrorCase& ec : cases) {
            CAPTURE(ec.id);
            for (const int mode : {0, 1, 2}) {
                CAPTURE(mode);
                BlueprintPanelView view = make_ready_series(ec.id);
                view.data.state = {ec.kind, ec.label, ec.detail};
                if (mode == 1) view.progress = make_launch_progress(false);
                else if (mode == 2) view.progress = make_launch_progress(true);
                const BlueprintPanelFrame frame = draw_panel(view);
                const ImDrawData* dd = ImGui::GetDrawData();
                CHECK(count_loading_bars_in_rect(dd, frame.content, ui.look) == 0);
                const std::string text = extract_text_in_rect(dd, frame.content, ui.look);
                CHECK(text.find(ec.label) != std::string::npos);
                CHECK(text.find(ec.detail) != std::string::npos);
                CHECK(text.find("Starting model process") == std::string::npos);
            }
        }

        // An incomplete source_gate (such as kResolveWaiting fallback to PanelStateKind::error)
        // still receives panel_run_stage inside draw_ui_loading_state.
        BlueprintPanelView waiting_err = make_ready_series("series_resolve_waiting");
        waiting_err.data.state = {PanelStateKind::error, "Data error", "resolve.waiting"};
        waiting_err.source_gate.total = 1;
        waiting_err.source_gate.ready = 0;
        waiting_err.source_gate.missing = "loss";
        waiting_err.source_gate.sources = {{"loss", caliper::SourceState::pending}};
        waiting_err.progress = make_launch_progress(false);
        const BlueprintPanelFrame wf = draw_panel(waiting_err);
        const ImDrawData* wdd = ImGui::GetDrawData();
        CHECK(count_loading_bars_in_rect(wdd, wf.content, ui.look) == 1);
        const std::string wtext = extract_text_in_rect(wdd, wf.content, ui.look);
        CHECK(wtext.find("View Loading") != std::string::npos);
        CHECK(wtext.find(expected_launch_reason) != std::string::npos);
    }
}

TEST_SUITE("gpu") {

TEST_CASE("draw: a series draws its line in its key colour, rising to the right") {
    if (!canvas()) return;
    const blueprint::Blueprint s = one_panel(kTensor, "primitive = \"series\"\ntitle = \"Loss curve\"\nbind = { y = \"w\" }");
    std::vector<float> v(100);
    for (int i = 0; i < 100; ++i) v[i] = (float)i;
    const Drawn d = draw_one(s, data({f32("y", "w", {100}, v)}, blueprint::Primitive::series));
    const Box b = content(d);
    const ImU32 line = blueprint_palette_color(0);
    const auto all = d.img.count(near(line, 24), b.x0, b.y0, b.x1, b.y1);
    CHECK(all.n > 150);
    // Rising: the line's pixels on the left lie lower than those on the right.
    const int mid = (b.x0 + b.x1) / 2;
    const auto left = d.img.count(near(line, 24), b.x0, b.y0, mid, b.y1);
    const auto right = d.img.count(near(line, 24), mid, b.y0, b.x1, b.y1);
    REQUIRE(left.n > 20);
    REQUIRE(right.n > 20);
    CHECK(left.cy > right.cy + 50);
    // Not in the title strip, which carries the title and the info.
    CHECK(d.img.count(near(line, 24), 0, 0, d.img.w, (int)d.frame.header.Max.y).n == 0);
    CHECK(d.img.count(bright, 0, 0, d.img.w, (int)d.frame.header.Max.y).n > 20);
}

TEST_CASE("draw: a heatmap's corner cells have the colormap's end colours") {
    if (!canvas()) return;
    const blueprint::Blueprint s = one_panel(kTensor, "primitive = \"heatmap\"\nbind = { values = \"w\" }\noptions = { colormap = \"viridis\" }");
    const Drawn d = draw_one(s, data({f32("values", "w", {2, 2}, {0, 1, 2, 3})}, blueprint::Primitive::heatmap));
    const uint32_t* lut = blueprint_colormap_lut(kCmapViridis);
    // Left of the colorbar, which also holds both ends.
    const int bar = (int)(d.img.w * 0.85);
    const auto lo = d.img.count(near(lut[0], 1), 0, 0, bar, d.img.h);
    const auto hi = d.img.count(near(lut[255], 1), 0, 0, bar, d.img.h);
    REQUIRE(lo.n > 2000);
    REQUIRE(hi.n > 2000);
    CHECK(lo.cx < hi.cx);   // the first cell at the top left,
    CHECK(lo.cy < hi.cy);   // the last at the bottom right
    // The colorbar beside it: the top of the bar is the high end.
    const auto bar_hi = d.img.count(near(lut[255], 1), bar, 0, d.img.w, d.img.h);
    const auto bar_lo = d.img.count(near(lut[0], 1), bar, 0, d.img.w, d.img.h);
    REQUIRE(bar_hi.n > 0);
    REQUIRE(bar_lo.n > 0);
    CHECK(bar_hi.cy < bar_lo.cy);
}

TEST_CASE("draw: an image keeps its rows in order and its aspect") {
    if (!canvas()) return;
    const blueprint::Blueprint s = one_panel(kTensor, "primitive = \"image\"\nbind = { values = \"w\" }");
    const std::vector<uint8_t> px = {255, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 255};   // 2 x 2: red over blue
    const Drawn d = draw_one(s, data({tensor<uint8_t>("values", "w", DType::u8, {2, 2, 3}, px)}, blueprint::Primitive::image));
    const auto red = d.img.count(near(0x0000ff, 1));
    const auto blue = d.img.count(near(0xff0000, 1));
    REQUIRE(red.n > 1000);
    REQUIRE(blue.n > 1000);
    CHECK(red.cy < blue.cy);
    // Square cells in a wide panel: the image is about as tall as it is wide.
    const Image::Count both = d.img.count([](uint32_t p) { return p == 0x0000ff || p == 0xff0000; });
    CHECK(both.n == red.n + blue.n);
    CHECK(std::abs(red.cx - blue.cx) < 2.0);
}

TEST_CASE("draw: points in 2-D and 3-D, flat and coloured") {
    if (!canvas()) return;
    const ImU32 flat = BlueprintLook{}.flat_point;
    std::vector<float> pos2, pos3, col;
    for (int i = 0; i < 400; ++i) {
        const float a = (float)i * 0.05f;
        pos2.insert(pos2.end(), {std::cos(a) * (1 + a), std::sin(a) * (1 + a)});
        pos3.insert(pos3.end(), {std::cos(a), std::sin(a), a * 0.1f});
        col.push_back((float)i);
    }
    {
        const blueprint::Blueprint s = one_panel(kTensor, "primitive = \"points\"\nbind = { positions = \"w\" }");
        const Drawn d = draw_one(s, data({f32("positions", "w", {400, 2}, pos2)}, blueprint::Primitive::points));
        CHECK(d.img.count(near(flat, 2)).n > 1000);
    }
    {
        const blueprint::Blueprint s = one_panel(kTensor, "primitive = \"points\"\nbind = { positions = \"w\" }");
        const Drawn d = draw_one(s, data({f32("positions", "w", {400, 3}, pos3)}, blueprint::Primitive::points));
        CHECK(d.img.count(near(flat, 2)).n > 500);
    }
    {
        const blueprint::Blueprint s = one_panel(kTensor, "primitive = \"points\"\nbind = { positions = \"w\", color = \"w\" }\n"
                                                "options = { colormap = \"magma\" }");
        const Drawn d = draw_one(s, data({f32("positions", "w", {400, 2}, pos2), f32("color", "w", {400}, col)},
                                         blueprint::Primitive::points));
        const uint32_t* lut = blueprint_colormap_lut(kCmapMagma);
        // The points and the colour key both hold the two ends.
        CHECK(d.img.count(near(lut[255], 3)).n > 100);
        CHECK(d.img.count(near(lut[128], 3)).n > 20);
        CHECK(d.img.count(near(flat, 2)).n == 0);
    }
    {
        // Class labels: each class in its categorical colour, the legend's
        // swatches at the right, and no colormap.
        std::vector<int64_t> labels;
        for (int i = 0; i < 400; ++i) labels.push_back(i % 4);
        const blueprint::Blueprint s = one_panel(kTensor, "primitive = \"points\"\nbind = { positions = \"w\", color = \"w\" }\n"
                                                "options = { colormap = \"magma\" }");
        const Drawn d = draw_one(s, data({f32("positions", "w", {400, 3}, pos3),
                                          tensor<int64_t>("color", "w", DType::i64, {400}, labels)},
                                         blueprint::Primitive::points));
        const Box b = content(d);
        for (int k = 0; k < 4; ++k) {
            CAPTURE(k);
            CHECK(d.img.count(near(blueprint_class_color(k), 2), b.x0, b.y0, b.x1, b.y1).n > 40);
            // The legend's swatch, at the top right.
            CHECK(d.img.count(near(blueprint_class_color(k), 2), b.x1 - 80, b.y0, b.x1, b.y0 + 120).n >= 25);
        }
        CHECK(d.img.count(near(blueprint_class_color(4), 2), b.x0, b.y0, b.x1, b.y1).n == 0);
        CHECK(d.img.count(near(blueprint_colormap_lut(kCmapMagma)[200], 3)).n == 0);
    }
}

TEST_CASE("draw: a 3-D cloud fills its panel") {
    if (!canvas()) return;
    // A cube of points from corner to corner: its spread on screen is the box's.
    std::vector<float> pos;
    for (int i = 0; i < 1000; ++i)
        pos.insert(pos.end(), {(float)(i % 10), (float)((i / 10) % 10), (float)(i / 100)});
    const blueprint::Blueprint s = one_panel(kTensor, "primitive = \"points\"\nbind = { positions = \"w\" }");
    for (const auto& size : {std::pair<int, int>{640, 400}, std::pair<int, int>{360, 640}}) {
        const Drawn d = draw_one(s, data({f32("positions", "w", {1000, 3}, pos)}, blueprint::Primitive::points), size.first,
                                 size.second);
        const Box b = content(d);
        int x0 = 1 << 30, x1 = -1, y0 = 1 << 30, y1 = -1;
        for (int y = b.y0; y < b.y1; ++y)
            for (int x = b.x0; x < b.x1; ++x)
                if (near(d.look.flat_point, 2)(d.img.rgb(x, y))) {
                    x0 = std::min(x0, x);
                    x1 = std::max(x1, x);
                    y0 = std::min(y0, y);
                    y1 = std::max(y1, y);
                }
        CAPTURE(size.first);
        REQUIRE(x1 > x0);
        // The cloud takes most of the panel along its tighter side.
        const double fill = std::max((double)(x1 - x0) / (b.x1 - b.x0), (double)(y1 - y0) / (b.y1 - b.y0));
        CHECK(fill > 0.6);
        CHECK(x0 >= b.x0);
        CHECK(x1 < b.x1);
    }
}

TEST_CASE("draw: a histogram's bars in the plot ink") {
    if (!canvas()) return;
    const blueprint::Blueprint s = one_panel(kTensor, "primitive = \"histogram\"\nbind = { values = \"w\" }\noptions = { bins = 8 }");
    std::vector<float> v;
    for (int i = 0; i < 64; ++i) v.push_back((float)(i % 8) * (float)(i % 3));
    const Drawn d = draw_one(s, data({f32("values", "w", {64}, v)}, blueprint::Primitive::histogram));
    const Box b = content(d);
    CHECK(d.img.count(near(d.look.line, 3), b.x0, b.y0, b.x1, b.y1).n > 2000);

    // On a log axis of counts, a bin of one value still shows as a bar.
    const blueprint::Blueprint lg = one_panel(kTensor, "primitive = \"histogram\"\nbind = { values = \"w\" }\n"
                                             "options = { bins = 4, range = [0.0, 4.0], y_log = true }");
    std::vector<float> w(10, 0.5f);
    w.push_back(3.5f);
    const Drawn l = draw_one(lg, data({f32("values", "w", {11}, w)}, blueprint::Primitive::histogram));
    const Box lb = content(l);
    const int quarter = (lb.x1 - lb.x0) / 4;
    CHECK(l.img.count(near(l.look.line, 3), lb.x1 - quarter, lb.y0, lb.x1, lb.y1).n > 200);
    CHECK(l.img.count(near(l.look.line, 3), lb.x0, lb.y0, lb.x0 + quarter + 40, lb.y1).n > 2000);
}

TEST_CASE("draw: a table shows the expected number of rows") {
    if (!canvas()) return;
    const blueprint::Blueprint s = one_panel(kMetrics, "primitive = \"table\"\nbind = { rows = \"m\" }");
    for (int n : {3, 7}) {
        json rows = json::array();
        for (int i = 0; i < n; ++i) rows.push_back(json::array({i, i * 0.5}));
        const Drawn d = draw_one(s, data({table("rows", "m", {{"step", "BIGINT"}, {"loss", "DOUBLE"}}, rows)},
                                         blueprint::Primitive::table));
        const Box b = content(d);
        // The lines of text under the title strip: the head, then one per row.
        CHECK(d.img.runs(bright, b.x0, b.x1, b.y0, b.y1) == n + 1);
        // The columns sit together at the left; the rest of the width is empty.
        const auto text = d.img.count(bright, b.x0, b.y0, b.x1, b.y1);
        CHECK(d.img.count(bright, b.x0 + 260, b.y0, b.x1, b.y1).n == 0);
        CHECK(text.n > 100);
    }
    // Many rows: the head and the rows that fit whole; the last row shown is
    // not cut by the panel's edge.
    json rows = json::array();
    for (int i = 0; i < 100; ++i) rows.push_back(json::array({i, i * 0.5}));
    for (int h : {400, 391}) {
        const Drawn d = draw_one(s, data({table("rows", "m", {{"step", "BIGINT"}, {"loss", "DOUBLE"}}, rows)},
                                         blueprint::Primitive::table),
                                 640, h);
        const Box b = content(d);
        const float row = sternbild::metric::row;
        const int fit = (int)std::floor((b.y1 - b.y0 - row) / row);
        CAPTURE(h);
        CHECK(d.img.runs(bright, b.x0, b.x1, b.y0, b.y1) == fit + 1);
    }
}

TEST_CASE("draw: a text panel shows its text and its value") {
    if (!canvas()) return;
    const blueprint::Blueprint s = one_panel(kMetrics, "primitive = \"text\"\nbind = { value = \"m.loss\" }\noptions = { text = \"Loss\" }");
    const Drawn d = draw_one(s, data({column("value", "m.loss", {0.5, 0.25})}, blueprint::Primitive::text));
    const Box b = content(d);
    // Two lines: the text, then the value in the large mono.
    CHECK(d.img.runs([](uint32_t p) { return (p & 0xff) > 120; }, b.x0, b.x1, b.y0, b.y1) == 2);
    CHECK(d.img.count(bright, b.x0, b.y0, b.x1, b.y1).n > 100);
}

TEST_CASE("draw: a page's own surface replaces a loading card's, as Caliper Web's page gives one") {
    if (!canvas()) return;
    caliper::SourceGate gate;
    gate.total = 1;
    gate.missing = "f";
    gate.unavailable = true;
    gate.sources["f"] = caliper::SourceState::unavailable;
    const LoadSurface instead{"Instrument not open in the app", "shows data when it is open in the app", 0, 0, false, true};
    const Image own = render(640, 400, [&](const ImRect& area) {
        LoadingRun run(nullptr);
        caliper_ui::draw_ui_loading_state(area.Min, area.Max, gate, caliper_ui::sternbild_ui_look());
    });
    const Image given = render(640, 400, [&](const ImRect& area) {
        LoadingRun run(nullptr, instead);
        caliper_ui::draw_ui_loading_state(area.Min, area.Max, gate, caliper_ui::sternbild_ui_look());
    });
    const Image direct = render(640, 400, [&](const ImRect& area) {
        caliper_ui::draw_load_surface(area.Min, area.Max, instead, caliper_ui::sternbild_ui_look());
    });
    CHECK(given.px == direct.px);
    CHECK(given.px != own.px);
}

TEST_CASE("draw: an unavailable and an empty panel show their state and no plot") {
    if (!canvas()) return;
    const blueprint::Blueprint s = parse("caliper_blueprint = 4\n[[source]]\nid = \"f\"\ncatalog = \"feed:gpu\"\n"
                               "[[panel]]\nid = \"p\"\nprimitive = \"series\"\nbind = { y = \"f.value\" }\n");
    for (const PanelData& pd : {failed("resolve.unavailable", "f"), data({column("y", "f.value", json::array())}, blueprint::Primitive::series)}) {
        const Drawn d = draw_one(s, pd);
        const Box b = content(d);
        // The plot's field, in the deep ink, is not drawn.
        CHECK(d.img.count(near(d.look.deep, 0), b.x0, b.y0, b.x1, b.y1).n == 0);
        // Two short lines at the middle: the state and the source.
        const int mx = (b.x0 + b.x1) / 2;
        CHECK(d.img.runs([](uint32_t p) { return (p & 0xff) > 100; }, mx - 150, mx + 150, b.y0, b.y1) == 2);
        CHECK(d.img.count(bright, b.x0, b.y0, b.x1, b.y0 + (b.y1 - b.y0) / 3).n == 0);
    }
}

TEST_CASE("draw: the runtime lays a blueprint out, draws every panel, tabs, previews and overlays") {
    if (!canvas()) return;
    std::ifstream in(std::string(CALIPER_BLUEPRINT_FIXTURES) + "/dashboard.blueprint.toml", std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    const blueprint::Blueprint s = parse(ss.str());

    // A source of known data for the three panels, counting its calls.
    struct Source : BlueprintPanelSource {
        int calls = 0;
        int framed_calls = 0;
        uint64_t rev = 1;
        bool busy = false;
        caliper_builder::DataSources sources;
        caliper_builder::DataSources* frame_sources() override { return &sources; }
        PanelData resolve(const blueprint::Blueprint&, std::string_view id) override {
            ++calls;
            if (sources.frame_open()) ++framed_calls;
            const std::string p(id);
            if (busy) {
                PanelData d;
                d.panel = p;
                d.error = caliper_builder::Error(caliper_codes::kResolveBusy, "A loader is running.", "worker");
                return d;
            }
            if (p == "curves") {
                std::vector<double> step, loss, acc;
                for (int i = 0; i < 200; ++i) {
                    step.push_back(i);
                    loss.push_back(2.0 * std::exp(-i / 50.0) + 0.1);
                    acc.push_back(0.1 + 0.8 * (1 - std::exp(-i / 40.0)));
                }
                return data({column("x", "metrics.step", step), column("y", "metrics.loss", loss, 0),
                             column("y", "metrics.accuracy", acc, 1)},
                            blueprint::Primitive::series, p);
            }
            if (p == "attention") {
                std::vector<float> v(16 * 16);
                for (int i = 0; i < 256; ++i) v[i] = (float)(i % 17 == 0);
                return data({f32("values", "attn", {16, 16}, v)}, blueprint::Primitive::heatmap, p);
            }
            json rows = json::array();
            for (int i = 0; i < 10; ++i) rows.push_back(json::array({i, 1.0 / (i + 1)}));
            return data({table("rows", "metrics", {{"step", "BIGINT"}, {"loss", "DOUBLE"}}, rows)}, blueprint::Primitive::table, p);
        }
        uint64_t revision() const override { return rev; }
    } source;

    BlueprintOffscreen* c = canvas();
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_source(&source);
    rt->set_blueprint(s);
    std::vector<BlueprintPanelFrame> frames;
    rt->set_overlay([&](const BlueprintPanelFrame& f) { frames.push_back(f); });
    const Image img = render(1440, 900, [&](const ImRect& area) {
        frames.clear();
        rt->draw(area, c->look());
    });
    CHECK(source.calls == 3);   // once each, not once a frame
    CHECK(source.framed_calls == 3);
    CHECK_FALSE(source.sources.frame_open());
    REQUIRE(rt->layout().panels.size() == 3);
    REQUIRE(frames.size() == 3);
    // Every panel draws something of its own in its rectangle.
    for (const auto& lp : rt->layout().panels) {
        CAPTURE(lp.id);
        const auto n = img.count(bright, (int)lp.rect.x, (int)lp.rect.y, (int)lp.rect.right(), (int)lp.rect.bottom());
        CHECK(n.n > 50);
        CHECK(rt->prepared(lp.id)->state.ready());
    }
    // The rules between the panels: the gap holds the rule colour.
    const BlueprintLayoutPanel* curves = rt->layout().find("curves");
    REQUIRE(curves);
    CHECK(img.rgb((int)curves->rect.right(), 200) == (c->look().rule & 0xffffff));
    // The two lines of the series in their key colours, and the table's head
    // carries the swatch of loss.
    CHECK(img.count(near(blueprint_palette_color(0), 30), (int)curves->rect.x, (int)curves->rect.y, (int)curves->rect.right(),
                    (int)curves->rect.bottom()).n > 100);
    CHECK(img.count(near(blueprint_palette_color(1), 30), (int)curves->rect.x, (int)curves->rect.y, (int)curves->rect.right(),
                    (int)curves->rect.bottom()).n > 100);

    // A preview swaps one panel's fragment and data, and is marked so.
    blueprint::Panel pv = *s.find_panel("rows");
    pv.title = "Preview rows";
    rt->set_preview(pv, data({}, blueprint::Primitive::table, "rows"));
    render(1440, 900, [&](const ImRect& area) {
        frames.clear();
        rt->draw(area, c->look());
    }, 1);
    bool marked = false;
    for (const auto& f : frames)
        if (f.id == "rows") marked = f.preview;
    CHECK(marked);
    rt->clear_preview("rows");

    // A new revision of the data resolves every panel again; a new blueprint only
    // the panels that changed.
    source.rev = 2;
    render(1440, 900, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
    CHECK(source.calls == 6);
    blueprint::Blueprint changed = s;
    for (auto& p : changed.panels)
        if (p.id == "rows") p.title = "Rows";
    rt->set_blueprint(changed);
    render(1440, 900, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
    CHECK(source.calls == 7);
    // While a loader keeps the session busy, every panel keeps the data it shows (the hold rule).
    source.busy = true;
    source.rev = 3;
    render(1440, 900, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
    for (const auto& lp : rt->layout().panels) {
        CAPTURE(lp.id);
        REQUIRE(rt->prepared(lp.id));
        CHECK(rt->prepared(lp.id)->state.ready());
    }
    c->with_context([&] { rt.reset(); });
}

TEST_CASE("draw: a panel in a hidden tab is resolved when its tab is chosen") {
    if (!canvas()) return;
    const blueprint::Blueprint s = parse(R"(caliper_blueprint = 4
[[source]]
id = "m"
catalog = "table:run"
[[panel]]
id = "a"
primitive = "text"
bind = { value = "m.loss" }
[[panel]]
id = "b"
primitive = "text"
bind = { value = "m.acc" }
[layout]
tabs = ["a", "b"]
)");
    struct Source : BlueprintPanelSource {
        std::vector<std::string> asked;
        PanelData resolve(const blueprint::Blueprint&, std::string_view id) override {
            asked.emplace_back(id);
            return data({column("value", std::string("m.") + (id == "a" ? "loss" : "acc"), {1.5})}, blueprint::Primitive::text,
                        std::string(id));
        }
    } source;
    BlueprintOffscreen* c = canvas();
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_source(&source);
    rt->set_blueprint(s);
    render(640, 400, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
    CHECK(source.asked == std::vector<std::string>{"a"});
    CHECK(rt->prepared("a") != nullptr);
    CHECK(rt->prepared("b") == nullptr);
    rt->tabs()[""] = 1;
    render(640, 400, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
    CHECK(source.asked == std::vector<std::string>{"a", "b"});
    REQUIRE(rt->prepared("b") != nullptr);
    CHECK(rt->prepared("b")->text.value == "1.5");
    c->with_context([&] { rt.reset(); });
}

TEST_CASE("draw: textures are released and freed once the backend has destroyed them") {
    if (!canvas()) return;
    BlueprintOffscreen* c = canvas();
    const blueprint::Blueprint s = one_panel(kTensor, "primitive = \"heatmap\"\nbind = { values = \"w\" }");
    BlueprintPanelView view;
    view.data = prepare_panel(s, s.panels[0], data({f32("values", "w", {4, 4}, std::vector<float>(16, 1.0f))}, blueprint::Primitive::heatmap));
    const size_t before = c->textures().live();
    render(320, 200, [&](const ImRect& area) { draw_blueprint_panel(view, area, c->look(), c->textures()); }, 1);
    CHECK(c->textures().live() == before + 1);
    REQUIRE(view.texture);
    CHECK(view.texture->Status == ImTextureStatus_OK);
    c->with_context([&] { c->textures().release(view.texture); });
    CHECK(c->textures().live() == before);
    // Two frames: the backend destroys it, and collect() frees it.
    render(320, 200, [&](const ImRect&) {}, 2);
}

TEST_CASE("draw: progress and error cards cover opaque stock child content") {
    if (!canvas()) return;
    auto* c = canvas();
    for (const auto primitive : {blueprint::Primitive::series, blueprint::Primitive::heatmap,
                                 blueprint::Primitive::image, blueprint::Primitive::table}) {
        CAPTURE(static_cast<int>(primitive));
        BlueprintPanelView view;
        view.data.id = "overlay";
        view.data.primitive = primitive;
        SeriesLine line;
        line.name = "line";
        line.x = {0, 1, 2};
        line.y = {0, 1, 2};
        view.data.series.lines.push_back(line);
        auto& grid = view.data.grid;
        grid.rows = grid.cols = grid.source_rows = grid.source_cols = 2;
        grid.values = {1, 2, 3, 4};
        grid.vmin = 1;
        grid.vmax = 4;
        grid.rgba.assign(16, 255);
        view.data.table.columns = {"value"};
        view.data.table.numeric = {true};
        view.data.table.cells.assign(20, {"42"});
        for (const bool error : {false, true}) {
            PanelProgress progress;
            progress.active = progress.translucent = true;
            progress.error = error;
            progress.label = error ? "Update failed" : "Update progress";
            progress.total = 10;
            progress.done = 5;
            view.progress = progress;
            BlueprintPanelFrame frame;
            const Image img = render(640, 400, [&](const ImRect& area) {
                frame = draw_blueprint_panel(view, area, c->look(), c->textures());
            });
            const auto ink = error ? sternbild::col::status_error : c->look().accent;
            CHECK(img.count(near(ink, 4), 220, 160, 420, 280).n > 200);
        }
        c->with_context([&] { c->textures().release(view.texture); });
    }
}

TEST_CASE("draw: a waiting panel shows its progress overlay and error state") {
    if (!canvas()) return;
    BlueprintOffscreen* c = canvas();
    const blueprint::Blueprint s = one_panel(kMetrics, "primitive = \"text\"\ntitle = \"Attribution Graph\"\n"
                                             "options = { text = \"The trace is not available.\" }");
    // Determinate bar fills proportional bronze pixels inside the content area.
    {
        BlueprintPanelView view;
        view.data = prepare_panel(s, s.panels[0], data({}, blueprint::Primitive::text));
        PanelProgress p;
        p.active = true;
        p.stage = "attribution";
        p.label = "Attribution batches (10/20)";
        p.done = 10;
        p.total = 20;
        p.elapsed_s = 3.5;
        view.progress = p;
        BlueprintPanelFrame frame;
        const Image img = render(640, 400, [&](const ImRect& area) {
            frame = draw_blueprint_panel(view, area, c->look(), c->textures());
        });
        const int x0 = (int)frame.content.Min.x, y0 = (int)frame.content.Min.y;
        const int x1 = (int)frame.content.Max.x, y1 = (int)frame.content.Max.y;
        CHECK(img.count(near(c->look().accent, 4), x0, y0, x1, y1).n > 200);
        CHECK(img.count(bright, x0, y0, x1, y1).n > 50);
    }
    // An opaque first-frame card holds the project. A terminal source error releases it.
    {
        BlueprintPanelView view;
        view.data.id = "world";
        view.data.primitive = blueprint::Primitive::scene;
        PanelProgress first_frame;
        first_frame.active = true;
        first_frame.label = "Rendering first frame";
        view.progress = first_frame;
        for (const bool unavailable : {false, true}) {
            view.scene = [unavailable](const ImRect& area) {
                if (unavailable) {
                    caliper::SourceGate gate;
                    gate.total = 1;
                    gate.unavailable = true;
                    caliper_ui::draw_ui_loading_state(area.Min, area.Max, gate, caliper_ui::sternbild_ui_look());
                }
                return true;
            };
            render(640, 400, [&](const ImRect& area) {
                ViewLoading project(true);
                draw_blueprint_panel(view, area, c->look(), c->textures());
                CHECK((project.gate() != nullptr) == !unavailable);
            });
        }
        view.data.state = {PanelStateKind::offline, "Source offline", "world"};
        render(640, 400, [&](const ImRect& area) {
            ViewLoading project(true);
            draw_blueprint_panel(view, area, c->look(), c->textures());
            CHECK_FALSE(project.gate());
        });
    }
    // A standalone held gate observes the stage without drawing another card.
    {
        BlueprintPanelView view;
        view.data.id = "held";
        view.data.primitive = blueprint::Primitive::scene;
        int loading_vertices = -1;
        view.scene = [&loading_vertices](const ImRect& area) {
            caliper::SourceGate gate;
            gate.total = 1;
            gate.missing = "next";
            gate.sources["next"] = caliper::SourceState::pending;
            auto* dl = ImGui::GetWindowDrawList();
            const int before = dl->VtxBuffer.Size;
            caliper_ui::draw_ui_loading_state(area.Min, area.Max, gate, caliper_ui::sternbild_ui_look(), nullptr, true);
            loading_vertices = dl->VtxBuffer.Size - before;
            return true;
        };
        render(640, 400, [&](const ImRect& area) {
            ViewLoading loading(true);
            const ViewLoading::Reports before = ViewLoading::reports();
            draw_blueprint_panel(view, area, c->look(), c->textures());
            CHECK(ViewLoading::reports().holds > before.holds);
            CHECK(ViewLoading::reports().waits == before.waits);
            CHECK(loading_vertices == 0);
        });
    }
    // Indeterminate bar animates a bronze segment even without counts.
    {
        BlueprintPanelView view;
        view.data = prepare_panel(s, s.panels[0], data({}, blueprint::Primitive::text));
        PanelProgress p;
        p.active = true;
        p.stage = "weights";
        p.label = "Loading model weights (stage 1/3)";
        p.elapsed_s = 1.2;
        view.progress = p;
        BlueprintPanelFrame frame;
        const Image img = render(640, 400, [&](const ImRect& area) {
            frame = draw_blueprint_panel(view, area, c->look(), c->textures());
        });
        const int x0 = (int)frame.content.Min.x, y0 = (int)frame.content.Min.y;
        const int x1 = (int)frame.content.Max.x, y1 = (int)frame.content.Max.y;
        CHECK(img.count(near(c->look().accent, 4), x0, y0, x1, y1).n > 100);
    }
    // Error overlay renders error ink and never leaves the panel blank.
    {
        BlueprintPanelView view;
        view.data = prepare_panel(s, s.panels[0], data({}, blueprint::Primitive::text));
        PanelProgress p;
        p.active = true;
        p.error = true;
        p.stage = "error";
        p.label = "Trace failed";
        p.detail = "Out of memory during attribution";
        view.progress = p;
        BlueprintPanelFrame frame;
        const Image img = render(640, 400, [&](const ImRect& area) {
            frame = draw_blueprint_panel(view, area, c->look(), c->textures());
        });
        const int x0 = (int)frame.content.Min.x, y0 = (int)frame.content.Min.y;
        const int x1 = (int)frame.content.Max.x, y1 = (int)frame.content.Max.y;
        CHECK(img.count(near(sternbild::col::status_error, 8), x0, y0, x1, y1).n > 200);
        CHECK(img.count([](uint32_t px) { return (px & 0xff) > 100; }, x0, y0, x1, y1).n > 250);
    }
}

TEST_CASE("draw: a launching UI panel renders one loading bar with the run stage on GPU") {
    if (!canvas()) return;
    BlueprintOffscreen* c = canvas();
    std::unique_ptr<caliper_ui::UiPanelHost> host;
    c->with_context([&] {
        host = std::make_unique<caliper_ui::UiPanelHost>();
        host->set_piece("gpu_launch_ui", "gpu_launch_ui", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.text("Ready")
    end,
}
)luau");
        REQUIRE_MESSAGE(host->diagnostic().ok(), host->diagnostic().message);
    });

    caliper_ui::UiFrameInput input;
    input.panel_id = "gpu_launch";
    input.bound_sources = {{"loss", "loss", caliper::SourceState::pending, {}}};

    PanelProgress prog;
    prog.active = true;
    prog.translucent = true;
    prog.stage = "starting";
    prog.label = "Starting model process";
    prog.elapsed_s = 2.2;

    BlueprintPanelView view;
    view.data.id = "gpu_launch_panel";
    view.data.title = "Class Separation";
    view.data.primitive = blueprint::Primitive::ui;
    view.progress = prog;
    view.ui = [&](const ImRect& area, const BlueprintLook& look) {
        ++input.frame;
        input.width = area.GetWidth();
        input.height = area.GetHeight();
        host->draw(area.Min, area.Max, input, blueprint_to_ui_look(look));
        return true;
    };

    BlueprintPanelFrame frame;
    const Image img = render(640, 400, [&](const ImRect& area) {
        frame = draw_blueprint_panel(view, area, c->look(), c->textures());
    });
    const int x0 = (int)frame.content.Min.x, y0 = (int)frame.content.Min.y;
    const int x1 = (int)frame.content.Max.x, y1 = (int)frame.content.Max.y;
    CHECK(img.count(near(c->look().accent, 4), x0, y0, x1, y1).n > 100);
    CHECK(img.count(bright, x0, y0, x1, y1).n > 50);

    c->with_context([&] {
        const ImDrawData* dd = ImGui::GetDrawData();
        REQUIRE(dd != nullptr);
        CHECK(count_loading_bars_in_rect(dd, frame.content, c->look()) == 1);
        const std::string text = extract_text_in_rect(dd, frame.content, c->look());
        CHECK(text.find("View Loading") != std::string::npos);
        if (sternbild::fonts().ok()) {
            CHECK(text.find("Starting model process \xC2\xB7 2.2 s") != std::string::npos);
        } else {
            CHECK(text.find("Starting model process") != std::string::npos);
        }
        CHECK(text.find("2.2s") == std::string::npos);
        CHECK(text.find('(') == std::string::npos);
        host.reset();
    });
}

}  // TEST_SUITE("gpu")

TEST_CASE("draw: the Slow badge comes from program.slow_pass on the program's panel and goes with it") {
    namespace cs = caliper_builder::blueprint;
    cs::Blueprint bp;
    bp.version = cs::kFormatVersion;
    cs::Panel world;
    world.id = "world";
    world.primitive = cs::Primitive::scene;
    world.bind["scene"].bindings = {"live:model"};
    bp.panels.push_back(world);
    cs::Panel image;                              // shows the view program.heat through a source
    image.id = "heat";
    image.primitive = cs::Primitive::image;
    image.bind["values"].bindings = {"heat_img"};
    bp.panels.push_back(image);
    cs::Source src;
    src.id = "heat_img";
    src.catalog = "live:program.heat";
    bp.sources.push_back(src);

    caliper_builder::ProgramStatus grid;           // a geometry output in the scene panel
    grid.id = "grid";
    grid.kind = "geometry";
    grid.state = "running";
    grid.panel = "world";
    grid.median_pass_ms = 9.0;
    caliper_builder::ProgramStatus heat;           // a pixels output, shown by the image panel
    heat.id = "heat";
    heat.kind = "pixels";
    heat.state = "running";
    heat.median_pass_ms = 51.0;
    CHECK(slow_program_panels(bp, {grid, heat}).empty());   // no warning: no badge

    grid.warning = caliper_builder::ProgramError{caliper_codes::kProgramSlowPass, "one pass in 3", 0, 0};
    heat.warning = caliper_builder::ProgramError{caliper_codes::kProgramSlowPass, "one pass in 102", 0, 0};
    auto slow = slow_program_panels(bp, {grid, heat});
    REQUIRE(slow.size() == 2);
    CHECK(slow.at("world") == doctest::Approx(9.0));
    CHECK(slow.at("heat") == doctest::Approx(51.0));

    heat.warning = caliper_builder::ProgramError{caliper_codes::kProgramOverBudget, "over budget", 0, 0};
    grid.warning.reset();                          // the warning clears: so does the badge
    CHECK(slow_program_panels(bp, {grid, heat}).empty());
    grid.warning = caliper_builder::ProgramError{caliper_codes::kProgramSlowPass, "one pass in 3", 0, 0};
    grid.state = "stopped";                        // only a running program has the badge
    CHECK(slow_program_panels(bp, {grid, heat}).empty());
}
