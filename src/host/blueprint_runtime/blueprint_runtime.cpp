// blueprint_runtime.cpp: the blueprint runtime (blueprint_runtime.h): the look, the
// textures, the drawing of each primitive and the runtime that lays a blueprint
// out and keeps its panels' data.
#include "blueprint_runtime/blueprint_runtime.h"
#include "../../caliper_codes.gen.h"
#include "blueprint_runtime/blueprint_annotations.h"
#include "blueprint_runtime/blueprint_live_host.h"
#include "blueprint_runtime/blueprint_shortcuts.h"
#include "blueprint_runtime/blueprint_transport.h"
#include "live/camera_drag.h"         // a right click on a 3-D points box, as on a scene
#include "live/live_views_scene.h"   // a scene drawn into a scene panel's rectangle
#include "live/live_scene.h"         // the scene view of a panel's entities
#include "live/ui_scene_host.h"      // embedded GPU scene viewports inside ui panels
#include "blueprint_runtime/blueprint_entities.h"
#include "scene/label_layout.h"   // fit_with_ellipsis
#include "draw/draw_host.h"                 // the programs of the scene panels
#include "scene/scene.h"   // kPalette

#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
#endif

#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <caliper_builder/session/session.h>
#include <caliper_builder/blueprint/colormaps.h>   // colormap_names
#include <caliper_builder/blueprint/state.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/programs/sandbox.h>
#include <caliper_builder/session/blueprint_edit.h>
#include <caliper_builder/session/piece_commands.h>   // resolve_pin
#include <caliper_builder/session/history.h>

#include <imgui_internal.h>
#include <implot.h>
#include <implot3d.h>
#include <implot3d_internal.h>   // the plot's rotation, to fit its box

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cctype>
#include <cstring>
#include <limits>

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


ImU32 with_alpha(ImU32 c, int a) { return (c & 0x00ffffffu) | ((ImU32)a << 24); }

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

// Evenly spaced round integer ticks in [lo, hi], about n of them (the live
// views' index_ticks).
std::vector<int64_t> index_ticks(double lo, double hi, int n) {
    std::vector<int64_t> out;
    if (!(hi >= lo) || !std::isfinite(lo) || !std::isfinite(hi)) return out;
    const double raw = std::max(hi - lo, 1e-9) / std::max(1, n);
    const double mag = std::pow(10.0, std::floor(std::log10(raw)));
    const double r = raw / mag;
    const double step = std::max(1.0, std::round((r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag));
    for (double t = std::ceil(lo / step) * step; t <= hi + step * 1e-9 && out.size() < 64; t += step)
        out.push_back((int64_t)std::llround(t));
    return out;
}

// About n round ticks in [lo, hi] (steps of 1, 2 or 5 times a power of ten).
std::vector<double> nice_ticks(double lo, double hi, int n) {
    std::vector<double> out;
    if (!(hi > lo) || !std::isfinite(lo) || !std::isfinite(hi)) return out;
    const double raw = (hi - lo) / std::max(1, n);
    const double mag = std::pow(10.0, std::floor(std::log10(raw)));
    const double r = raw / mag;
    const double step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag;
    for (double t = std::ceil(lo / step - 1e-9) * step; t <= hi + step * 1e-9 && out.size() < 32; t += step)
        out.push_back(std::fabs(t) < step * 1e-9 ? 0.0 : t);
    return out;
}

// ImPlot colormaps of the sixteen blueprint colormaps, added once per ImPlot context, each named
// "caliper.<name>" from caliper_builder::blueprint::colormap_names().
ImPlotColormap implot_colormap(int cm) {
    static const std::vector<std::string> kNames = [] {
        std::vector<std::string> v;
        for (const std::string& n : caliper_builder::blueprint::colormap_names()) v.push_back("caliper." + n);
        return v;
    }();
    const int i = std::clamp(cm, 0, int(kNames.size()) - 1);
    ImPlotColormap id = ImPlot::GetColormapIndex(kNames[i].c_str());
    if (id < 0) {
        const uint32_t* lut = blueprint_colormap_lut(i);
        ImU32 cols[256];
        for (int k = 0; k < 256; ++k) cols[k] = (ImU32)lut[k];
        id = ImPlot::AddColormap(kNames[i].c_str(), cols, 256, false);
    }
    return id;
}

// The house's plot style for one plot, popped by pop_plot_style().
void push_plot_style(const BlueprintLook& L) {
    ImPlot::PushStyleColor(ImPlotCol_FrameBg, IM_COL32_BLACK_TRANS);
    ImPlot::PushStyleColor(ImPlotCol_PlotBg, L.deep);
    ImPlot::PushStyleColor(ImPlotCol_PlotBorder, L.rule);
    ImPlot::PushStyleColor(ImPlotCol_LegendBg, with_alpha(L.ground, 230));
    ImPlot::PushStyleColor(ImPlotCol_LegendBorder, L.rule);
    ImPlot::PushStyleColor(ImPlotCol_LegendText, L.secondary);
    ImPlot::PushStyleColor(ImPlotCol_InlayText, L.secondary);
    ImPlot::PushStyleColor(ImPlotCol_AxisText, L.faint);
    ImPlot::PushStyleColor(ImPlotCol_AxisGrid, L.rule_faint);
    ImPlot::PushStyleColor(ImPlotCol_AxisTick, L.rule);
    const float s = L.text_scale;
    ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(4.0f * s, 6.0f * s));
    ImPlot::PushStyleVar(ImPlotStyleVar_LabelPadding, ImVec2(5.0f * s, 4.0f * s));
    ImPlot::PushStyleVar(ImPlotStyleVar_MajorTickLen, ImVec2(4.0f * s, 4.0f * s));
    ImPlot::PushStyleVar(ImPlotStyleVar_MinorTickLen, ImVec2(2.0f * s, 2.0f * s));
    ImPlot::PushStyleVar(ImPlotStyleVar_FitPadding, ImVec2(0.0f, 0.0f));
    ImPlot::PushStyleVar(ImPlotStyleVar_LegendPadding, ImVec2(8.0f * s, 8.0f * s));
    ImPlot::PushStyleVar(ImPlotStyleVar_LegendInnerPadding, ImVec2(6.0f * s, 4.0f * s));
    ImGui::PushFont(L.mono, L.mono_size - 1.0f);
}

void pop_plot_style() {
    ImGui::PopFont();
    ImPlot::PopStyleVar(7);
    ImPlot::PopStyleColor(10);
}

void push_plot3d_style(const BlueprintLook& L) {
    ImPlot3D::PushStyleColor(ImPlot3DCol_FrameBg, IM_COL32_BLACK_TRANS);
    ImPlot3D::PushStyleColor(ImPlot3DCol_PlotBg, L.deep);
    ImPlot3D::PushStyleColor(ImPlot3DCol_PlotBorder, L.rule);
    ImPlot3D::PushStyleColor(ImPlot3DCol_AxisText, L.faint);
    ImPlot3D::PushStyleColor(ImPlot3DCol_AxisGrid, L.rule_faint);
    ImPlot3D::PushStyleColor(ImPlot3DCol_AxisTick, L.rule);
    ImGui::PushFont(L.mono, L.mono_size - 1.0f);
}

void pop_plot3d_style() {
    ImGui::PopFont();
    ImPlot3D::PopStyleColor(6);
}

// Limits [lo, hi] of values with padding: `pad` of the span on a linear
// axis, of the decades on a log axis (the live views' log fit), and a span of
// one around a flat value.
bool fit_limits(const std::vector<double>& v, bool log, double pad, double* lo, double* hi) {
    double a = INFINITY, b = -INFINITY;
    for (double x : v) {
        if (!std::isfinite(x) || (log && x <= 0.0)) continue;
        a = std::min(a, x);
        b = std::max(b, x);
    }
    if (!(b >= a)) return false;
    if (log) {
        const double l = std::log10(a), h = std::log10(b), p = std::max(0.05, (h - l) * pad);
        *lo = std::pow(10.0, l - p);
        *hi = std::pow(10.0, h + p);
    } else if (b == a) {
        *lo = a - 0.5;
        *hi = b + 0.5;
    } else {
        *lo = a - (b - a) * pad;
        *hi = b + (b - a) * pad;
    }
    return true;
}

const char* label_or_null(const std::string& s) { return s.empty() ? nullptr : s.c_str(); }

// Labelled ticks for a log axis over [lo, hi]: 1, 2 and 5 of each decade, or
// only the decades when there are more than four of them. ImPlot's own log
// ticks label only the decades, which leaves a short range with one label.
void setup_log_ticks(ImAxis axis, double lo, double hi) {
    if (!(lo > 0.0) || !(hi > lo)) return;
    const int d0 = (int)std::floor(std::log10(lo)), d1 = (int)std::ceil(std::log10(hi));
    const bool decades_only = d1 - d0 > 4;
    std::vector<double> v;
    std::vector<std::string> text;
    // Every whole multiple of a decade gets a grid line, so the spacing reads
    // as a log axis; 1, 2 and 5 carry labels.
    for (int d = d0; d <= d1 && v.size() < 160; ++d)
        for (int m = 1; m <= 9; ++m) {
            const double t = m * std::pow(10.0, d);
            if (t < lo || t > hi) continue;
            const bool label = decades_only ? m == 1 : (m == 1 || m == 2 || m == 5);
            if (decades_only && d1 - d0 > 12 && m != 1) continue;
            v.push_back(t);
            text.push_back(label ? blueprint_fmt4(t) : std::string());
        }
    if (v.empty()) return;
    std::vector<const char*> labels;
    for (const auto& t : text) labels.push_back(t.c_str());
    ImPlot::SetupAxisTicks(axis, v.data(), (int)v.size(), labels.data());
}

ImPlotFlags plot_flags(bool legend) {
    return ImPlotFlags_NoTitle | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect | ImPlotFlags_NoMouseText |
           (legend ? 0 : ImPlotFlags_NoLegend);
}

// ---- the selection --------------------------------------------------------------

// Whether a shift-drag may start or runs on this panel's plot: the plot then
// takes no input of its own, so the drag selects instead of panning.
bool selection_input(const BlueprintPanelView& v, const ImRect& c) {
    if (!v.selection) return false;
    return v.selecting || (ImGui::GetIO().KeyShift && ImGui::IsMouseHoveringRect(c.Min, c.Max, false));
}

// Inside BeginPlot, after the data: the shift-drag that makes a selection
// (`rect`: a rectangle of points; otherwise a range of x), and the
// selection drawn in bronze when it is this panel's.
void selection_gesture(BlueprintPanelView& v, const BlueprintLook& L, bool rect) {
    if (!v.selection) return;
    BlueprintSelection& sel = *v.selection;
    const ImVec2 pp = ImPlot::GetPlotPos(), ps = ImPlot::GetPlotSize();
    const bool over = ImGui::IsMouseHoveringRect(pp, ImVec2(pp.x + ps.x, pp.y + ps.y), false);
    const ImPlotPoint m = ImPlot::GetPlotMousePos();
    if (!v.selecting && over && ImGui::GetIO().KeyShift && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        v.selecting = true;
        v.select_from[0] = m.x;
        v.select_from[1] = m.y;
    }
    const ImPlotRect lim = ImPlot::GetPlotLimits();
    double x0, x1, y0, y1;
    bool show = false;
    if (v.selecting) {
        x0 = std::min(v.select_from[0], m.x);
        x1 = std::max(v.select_from[0], m.x);
        y0 = rect ? std::min(v.select_from[1], m.y) : lim.Y.Min;
        y1 = rect ? std::max(v.select_from[1], m.y) : lim.Y.Max;
        show = true;
        if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            v.selecting = false;
            const ImVec2 a = ImPlot::PlotToPixels(v.select_from[0], v.select_from[1]);
            const ImVec2 b = ImPlot::PlotToPixels(m.x, m.y);
            if (std::fabs(a.x - b.x) < 3.0f && (!rect || std::fabs(a.y - b.y) < 3.0f)) {
                if (sel.panel == v.data.id) sel = {};   // a shift-click clears it
                show = false;
            } else {
                sel = {};
                sel.kind = rect ? BlueprintSelection::Kind::points : BlueprintSelection::Kind::range;
                sel.panel = v.data.id;
                sel.x0 = x0;
                sel.x1 = x1;
                sel.y0 = rect ? y0 : 0.0;
                sel.y1 = rect ? y1 : 0.0;
            }
        }
    } else if (!sel.empty() && sel.panel == v.data.id) {
        x0 = sel.x0;
        x1 = sel.x1;
        y0 = sel.kind == BlueprintSelection::Kind::points ? sel.y0 : lim.Y.Min;
        y1 = sel.kind == BlueprintSelection::Kind::points ? sel.y1 : lim.Y.Max;
        show = true;
    }
    if (!show) return;
    ImPlot::PushPlotClipRect();
    ImDrawList* dl = ImPlot::GetPlotDrawList();
    ImVec2 a = ImPlot::PlotToPixels(x0, y1), b = ImPlot::PlotToPixels(x1, y0);
    a = ImVec2(std::round(a.x), std::round(a.y));
    b = ImVec2(std::round(b.x), std::round(b.y));
    dl->AddRectFilled(a, b, sternbild::with_alpha(L.accent, 46));
    if (rect) {
        dl->AddRect(a, b, L.accent, 0.0f, 0, 1.0f);
    } else {
        dl->AddRectFilled(ImVec2(a.x, a.y), ImVec2(a.x + 1.0f, b.y), L.accent);
        dl->AddRectFilled(ImVec2(b.x - 1.0f, a.y), ImVec2(b.x, b.y), L.accent);
    }
    ImPlot::PopPlotClipRect();
}

// ---- the primitives ------------------------------------------------------------

void draw_series(BlueprintPanelView& v, const ImRect& c, const BlueprintLook& L) {
    const PreparedPanel& p = v.data;
    const PreparedSeries& S = p.series;
    const bool legend = S.lines.size() > 1;
    push_plot_style(L);
    const ImPlotFlags flags = plot_flags(legend) | (selection_input(v, c) ? ImPlotFlags_NoInputs : 0);
    if (ImPlot::BeginPlot("##blueprint.series", c.GetSize(), flags)) {
        ImPlot::SetupAxes(label_or_null(p.x_label), label_or_null(p.y_label));
        if (p.x_log) ImPlot::SetupAxisScale(ImAxis_X1, ImPlotScale_Log10);
        if (p.y_log) ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
        if (legend) ImPlot::SetupLegend(ImPlotLocation_NorthEast);
        const bool fit = v.fit_frames > 0;
        if (fit) {
            // The data's extents, kept for the log axes' ticks.
            std::vector<double> xs, ys;
            for (const auto& l : S.lines) {
                xs.insert(xs.end(), l.x.begin(), l.x.end());
                ys.insert(ys.end(), l.y.begin(), l.y.end());
            }
            if (!fit_limits(xs, p.x_log, 0.0, &v.x_extent[0], &v.x_extent[1])) v.x_extent[0] = v.x_extent[1] = 0.0;
            if (!fit_limits(ys, p.y_log, 0.05, &v.y_extent[0], &v.y_extent[1])) v.y_extent[0] = v.y_extent[1] = 0.0;
        }
        // A fixed range on a log axis whose end is not above zero takes that
        // end from the data instead.
        double xr[2] = {p.x_range[0], p.x_range[1]}, yr[2] = {p.y_range[0], p.y_range[1]};
        if (p.x_log && p.has_x_range && xr[0] <= 0.0) xr[0] = v.x_extent[0] > 0.0 ? v.x_extent[0] : xr[1] * 1e-3;
        if (p.y_log && p.has_y_range && yr[0] <= 0.0) yr[0] = v.y_extent[0] > 0.0 ? v.y_extent[0] : yr[1] * 1e-3;
        const bool x_fixed = p.has_x_range && xr[1] > xr[0] && (!p.x_log || xr[0] > 0.0);
        const bool y_fixed = p.has_y_range && yr[1] > yr[0] && (!p.y_log || yr[0] > 0.0);
        if (p.x_log) setup_log_ticks(ImAxis_X1, x_fixed ? xr[0] : v.x_extent[0], x_fixed ? xr[1] : v.x_extent[1]);
        if (p.y_log) setup_log_ticks(ImAxis_Y1, y_fixed ? yr[0] : v.y_extent[0], y_fixed ? yr[1] : v.y_extent[1]);
        if (x_fixed) {
            ImPlot::SetupAxisLimits(ImAxis_X1, xr[0], xr[1], ImPlotCond_Always);
        } else if (fit) {
            std::vector<double> xs;
            for (const auto& l : S.lines) xs.insert(xs.end(), l.x.begin(), l.x.end());
            double lo, hi;
            if (fit_limits(xs, p.x_log, 0.0, &lo, &hi)) ImPlot::SetupAxisLimits(ImAxis_X1, lo, hi, ImPlotCond_Always);
        }
        if (y_fixed) {
            ImPlot::SetupAxisLimits(ImAxis_Y1, yr[0], yr[1], ImPlotCond_Always);
        } else if (fit) {
            std::vector<double> ys;
            for (const auto& l : S.lines) ys.insert(ys.end(), l.y.begin(), l.y.end());
            double lo, hi;
            if (fit_limits(ys, p.y_log, 0.05, &lo, &hi)) ImPlot::SetupAxisLimits(ImAxis_Y1, lo, hi, ImPlotCond_Always);
        }
        for (size_t i = 0; i < S.lines.size(); ++i) {
            const SeriesLine& l = S.lines[i];
            if (l.y.empty()) continue;
            ImPlotSpec line;
            line.LineColor = ImGui::ColorConvertU32ToFloat4(v.key ? v.key->color(l.name) : blueprint_palette_color(i));
            line.LineWeight = 1.25f * L.text_scale;
            ImPlot::PlotLine(l.name.c_str(), l.x.data(), l.y.data(), (int)l.y.size(), line);
        }
        // Hover: the nearest step of each line, by name and value.
        if (ImPlot::IsPlotHovered() && !S.lines.empty()) {
            const double mx = ImPlot::GetPlotMousePos().x;
            std::string tip;
            for (const auto& l : S.lines) {
                if (l.x.empty()) continue;
                const auto it = std::lower_bound(l.x.begin(), l.x.end(), mx);
                size_t i = (size_t)std::min<ptrdiff_t>(it - l.x.begin(), (ptrdiff_t)l.x.size() - 1);
                if (i > 0 && std::fabs(l.x[i - 1] - mx) < std::fabs(l.x[i] - mx)) --i;
                if (tip.empty()) tip = S.x_name + " " + blueprint_fmt4(l.x[i]);
                tip += "\n" + l.name + " " + blueprint_fmt4(l.y[i]);
            }
            if (!tip.empty()) ImGui::SetTooltip("%s", tip.c_str());
        }
        selection_gesture(v, L, false);
        if (v.blueprint_panel && v.instruments) {   // blueprint_transport.h, blueprint_annotations.h
            draw_cursor_line(*v.blueprint_panel, *v.instruments);
            draw_plot_annotations(*v.blueprint_panel, *v.instruments);
        }
        ImPlot::EndPlot();
    }
    pop_plot_style();
}

void draw_histogram(BlueprintPanelView& v, const ImRect& c, const BlueprintLook& L) {
    const PreparedPanel& p = v.data;
    const PreparedHistogram& H = p.histogram;
    const size_t B = H.counts.size();
    const double w = B ? (H.hi - H.lo) / (double)B : 1.0;
    std::vector<double> xs(B), ys(B);
    for (size_t i = 0; i < B; ++i) {
        xs[i] = H.lo + ((double)i + 0.5) * w;
        ys[i] = H.counts[i];
    }
    push_plot_style(L);
    if (ImPlot::BeginPlot("##blueprint.histogram", c.GetSize(), plot_flags(false))) {
        ImPlot::SetupAxes(label_or_null(p.x_label), label_or_null(p.y_label));
        if (p.y_log) ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
        if (v.fit_frames > 0) {
            ImPlot::SetupAxisLimits(ImAxis_X1, H.lo, H.hi, ImPlotCond_Always);
            double lo = 0.0, hi = 1.0;
            if (p.y_log) {
                // Counts on a log axis start under 1, so that a bin of one
                // value shows as a bar; the ticks start at 1.
                double top = 1.0;
                for (double y : ys) top = std::max(top, y);
                lo = 0.5;
                hi = std::pow(10.0, std::log10(top) + std::max(0.05, (std::log10(top) - std::log10(lo)) * 0.05));
                v.y_extent[0] = 1.0;
                v.y_extent[1] = hi;
            } else {
                double top = 0.0;
                for (double y : ys) top = std::max(top, y);
                hi = top > 0.0 ? top * 1.05 : 1.0;
            }
            ImPlot::SetupAxisLimits(ImAxis_Y1, lo, hi, ImPlotCond_Always);
        }
        if (p.y_log) setup_log_ticks(ImAxis_Y1, v.y_extent[0], v.y_extent[1]);
        ImPlotSpec bars;
        bars.FillColor = bars.LineColor = ImGui::ColorConvertU32ToFloat4(L.line);
        bars.LineWeight = 0.0f;
        if (B) ImPlot::PlotBars("count", xs.data(), ys.data(), (int)B, w * 0.92, bars);
        if (ImPlot::IsPlotHovered() && B) {
            const double fi = std::floor((ImPlot::GetPlotMousePos().x - H.lo) / w);
            if (fi >= 0.0 && fi < (double)B) {
                const size_t i = (size_t)fi;
                ImGui::SetTooltip("%s %s\ncount %s", p.x_label.c_str(), blueprint_fmt4(xs[i]).c_str(),
                                  blueprint_fmt4(ys[i]).c_str());
            }
        }
        if (v.blueprint_panel && v.instruments) draw_plot_annotations(*v.blueprint_panel, *v.instruments);   // blueprint_annotations.h
        ImPlot::EndPlot();
    }
    pop_plot_style();
}

// A heatmap or an image as the live views draw them on a page: the texture
// over axes of row and column indices in the mono face, the dims' names, and
// a heatmap's colorbar at the right; a heatmap stretched to the area, an
// image at equal units across and down.
void draw_grid(BlueprintPanelView& v, const ImRect& c, const BlueprintLook& L, BlueprintTextures& textures, bool image) {
    const PreparedPanel& p = v.data;
    const PreparedGrid& G = p.grid;
    if (!v.texture && !G.rgba.empty()) v.texture = textures.create(G.cols, G.rows, G.rgba.data());
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float afs = L.mono_size - 1.0f;   // the live views' axes in a window
    const float k = afs / 10.5f;
    // A heatmap's colorbar carries the values of its ends and of round steps
    // between them, right of the bar.
    std::vector<double> bar_ticks;
    std::vector<std::string> bar_labels;
    float bar_label_w = 0.0f;
    if (!image) {
        const float est_h = c.GetHeight() - 48.0f * k;
        bar_ticks = nice_ticks(G.vmin, G.vmax, std::max(2, (int)(est_h / (48.0f * k))));
        for (double t : bar_ticks) {
            bar_labels.push_back(blueprint_fmt4(t));
            bar_label_w = std::max(bar_label_w, text_size(L.mono, afs, bar_labels.back()).x);
        }
    }
    const float ml = 46.0f * k, mt = 16.0f * k, mb = 32.0f * k;
    const float mr = image ? 10.0f * k : 26.0f * k + (bar_labels.empty() ? 0.0f : 6.0f * k + bar_label_w);
    float ax = c.Min.x + ml, ay = c.Min.y + mt;
    float aw = c.GetWidth() - ml - mr, ah = c.GetHeight() - mt - mb;
    if (aw < 4.0f || ah < 4.0f || G.rows <= 0 || G.cols <= 0) return;
    const double W = G.source_cols, H = G.source_rows;
    if (image) {
        // Equal units, centred in the area.
        const double kf = std::min(aw / W, ah / H);
        const float iw = (float)(W * kf), ih = (float)(H * kf);
        ax += std::floor((aw - iw) * 0.5f);
        ay += std::floor((ah - ih) * 0.5f);
        aw = iw;
        ah = ih;
    }
    ax = std::round(ax);
    ay = std::round(ay);
    aw = std::round(aw);
    ah = std::round(ah);
    if (v.texture) {
        const ImGuiPlatformIO& pio = ImGui::GetPlatformIO();
        const bool magnify = std::min(aw / (float)G.cols, ah / (float)G.rows) * ImGui::GetIO().DisplayFramebufferScale.x >= 1.0f;
        if (magnify && pio.DrawCallback_SetSamplerNearest) dl->AddCallback(pio.DrawCallback_SetSamplerNearest, nullptr);
        dl->AddImage(v.texture->GetTexRef(), ImVec2(ax, ay), ImVec2(ax + aw, ay + ah));
        if (magnify && pio.DrawCallback_SetSamplerLinear) dl->AddCallback(pio.DrawCallback_SetSamplerLinear, nullptr);
    }
    // The frame, the ticks at cell centres, labelled with source indices.
    // The frame on the pixels around the area, never over its cells.
    dl->AddRect(ImVec2(ax - 1.0f, ay - 1.0f), ImVec2(ax + aw + 1.0f, ay + ah + 1.0f), L.rule);
    const float sx = aw / (float)W, sy = ah / (float)H;
    for (int64_t col : index_ticks(0.0, W - 1, std::max(2, (int)(aw / (70 * k))))) {
        const float x = std::round(ax + (float)(col + 0.5) * sx) + 0.5f;
        dl->AddLine(ImVec2(x, ay + ah + 0.5f), ImVec2(x, ay + ah + 4.5f), L.rule);
        const std::string t = std::to_string(col);
        const ImVec2 ts = text_size(L.mono, afs, t);
        text_at(dl, L.mono, afs, ImVec2(x - ts.x * 0.5f, ay + ah + 6.0f * k), L.faint, t);
    }
    for (int64_t row : index_ticks(0.0, H - 1, std::max(2, (int)(ah / (36 * k))))) {
        const float y = std::round(ay + (float)(row + 0.5) * sy) + 0.5f;
        dl->AddLine(ImVec2(ax - 0.5f, y), ImVec2(ax - 4.5f, y), L.rule);
        const std::string t = std::to_string(row);
        const ImVec2 ts = text_size(L.mono, afs, t);
        text_at(dl, L.mono, afs, ImVec2(ax - 6.0f * k - ts.x, y - ts.y * 0.5f), L.faint, t);
    }
    if (!p.x_label.empty()) {
        const ImVec2 ts = text_size(L.mono, afs, p.x_label);
        text_at(dl, L.mono, afs, ImVec2(ax + aw - ts.x, ay + ah + 19.0f * k), L.faint, p.x_label);
    }
    if (!p.y_label.empty()) {
        const ImVec2 ts = text_size(L.mono, afs, p.y_label);
        text_at(dl, L.mono, afs, ImVec2(std::max(c.Min.x, ax - 6.0f * k - ts.x), ay - 4.0f * k - ts.y), L.faint,
                p.y_label);
    }
    if (!image) {
        // The colorbar: the colormap from its top (index 255) to its bottom.
        const uint32_t* lut = blueprint_colormap_lut(G.colormap);
        const float bx = std::round(ax + aw + 8.0f * k), bw = std::round(8.0f * k);
        const int n = std::max(2, (int)std::floor(ah));
        for (int i = 0; i < n; ++i) {
            const int idx = (int)std::lround(255.0 * (1.0 - (double)i / (n - 1)));
            dl->AddRectFilled(ImVec2(bx, ay + i * ah / n), ImVec2(bx + bw, ay + (i + 1) * ah / n), (ImU32)lut[idx]);
        }
        dl->AddRect(ImVec2(bx - 1.0f, ay - 1.0f), ImVec2(bx + bw + 1.0f, ay + ah + 1.0f), L.rule);
        const double span = (double)G.vmax - (double)G.vmin;
        for (size_t i = 0; i < bar_ticks.size() && span > 0.0; ++i) {
            const float y = std::round(ay + ah * (float)(1.0 - (bar_ticks[i] - G.vmin) / span)) + 0.5f;
            dl->AddLine(ImVec2(bx + bw + 0.5f, y), ImVec2(bx + bw + 3.5f * k, y), L.rule);
            const ImVec2 ts = text_size(L.mono, afs, bar_labels[i]);
            text_at(dl, L.mono, afs, ImVec2(bx + bw + 6.0f * k, std::clamp(y - ts.y * 0.5f, ay - ts.y * 0.5f, ay + ah - ts.y * 0.5f)),
                    L.faint, bar_labels[i]);
        }
    }
    // Hover: the cell under the pointer, by its indices and value.
    const ImVec2 m = ImGui::GetIO().MousePos;
    if (ImGui::IsWindowHovered() && m.x >= ax && m.y >= ay && m.x < ax + aw && m.y < ay + ah) {
        const int col = std::min(G.source_cols - 1, (int)((m.x - ax) / sx));
        const int row = std::min(G.source_rows - 1, (int)((m.y - ay) / sy));
        const int gr = std::min(G.rows - 1, row / G.stride_r), gc = std::min(G.cols - 1, col / G.stride_c);
        if (!G.values.empty())
            ImGui::SetTooltip("(%d, %d)\nvalue %s", row, col, blueprint_fmt4(G.values[(size_t)gr * G.cols + gc]).c_str());
        else {
            const uint8_t* q = &G.rgba[((size_t)gr * G.cols + gc) * 4];
            ImGui::SetTooltip("(%d, %d)\nrgba %u %u %u %u", row, col, q[0], q[1], q[2], q[3]);
        }
    }
}

// The colour key of a points panel: the colormap's scale, named by the
// colour binding, in a column at the right of the content; for class labels
// a legend over the plot's top right corner instead, as a series' legend
// sits, so the cloud keeps the panel's width.
float points_key_width(const PreparedPoints& P, const BlueprintLook& L) {
    if (P.rgba.empty() || !P.classes.empty()) return 0.0f;
    const float afs = L.mono_size - 1.0f;
    return std::round(std::max(60.0f, text_size(L.mono, afs, "-0.000e-0").x + 26.0f) * L.text_scale);
}

// The legend of the classes: the colour binding's name over a swatch and the
// label of each class (the live points view's classes), in a box at the top
// right of `r`.
void draw_class_legend(const PreparedPoints& P, const ImRect& r, const BlueprintLook& L) {
    if (P.classes.empty()) return;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float afs = L.mono_size - 1.0f, s = L.text_scale;
    const float sw = std::round(7.0f * s), gap = std::round(5.0f * s), pad = std::round(6.0f * s);
    const float line = std::round(L.mono_size + 5.0f * s);
    float w = text_size(L.mono, afs, P.color_name).x;
    for (int c : P.classes) w = std::max(w, sw + gap + text_size(L.mono, L.mono_size, std::to_string(c)).x);
    const size_t rows = std::min<size_t>(P.classes.size(), (size_t)std::max(0.0f, (r.GetHeight() - 2.0f * pad) / line - 1.0f));
    const ImVec2 b1(r.Max.x - std::round(8.0f * s), r.Min.y + std::round(8.0f * s));
    const ImVec2 b0(b1.x - std::round(w + 2.0f * pad), b1.y);
    const ImVec2 b2(b1.x, b1.y + std::round(2.0f * pad + line * (float)(rows + 1)));
    dl->AddRectFilled(b0, b2, with_alpha(L.ground, 230));
    dl->AddRect(b0, b2, L.rule);
    float y = b0.y + pad;
    text_at(dl, L.mono, afs, ImVec2(b0.x + pad, y), L.faint, P.color_name);
    y += line;
    for (size_t i = 0; i < rows; ++i) {
        const std::string t = std::to_string(P.classes[i]);
        const ImVec2 ts = text_size(L.mono, L.mono_size, t);
        const float cy = std::round(y + ts.y * 0.5f);
        dl->AddRectFilled(ImVec2(b0.x + pad, cy - sw * 0.5f), ImVec2(b0.x + pad + sw, cy + sw * 0.5f),
                          (ImU32)blueprint_class_color(P.classes[i]));
        text_at(dl, L.mono, L.mono_size, ImVec2(b0.x + pad + sw + gap, y), L.secondary, t);
        y += line;
    }
}

void draw_points_key(const PreparedPoints& P, const ImRect& r, const BlueprintLook& L) {
    if (P.rgba.empty() || !P.classes.empty()) return;
    push_plot_style(L);
    ImGui::SetCursorScreenPos(r.Min);
    ImPlot::ColormapScale(P.color_name.c_str(), P.cmin, P.cmax, r.GetSize(), "%.3g", 0, implot_colormap(P.colormap));
    pop_plot_style();
}

// The view scale that makes the 3-D box, as the current rotation shows it,
// fill `fill` of the plot's width and height: the box's corners projected
// as ImPlot3D projects them (view scale times the rotated corner), against
// ImPlot3D's view scale of min(w, h) / 1.8 at a factor of 1.
float points3d_view_factor(const ImVec2& size, float fill) {
    ImPlot3DPlot* plot = ImPlot3D::GetCurrentPlot();
    if (!plot || size.x <= 0.0f || size.y <= 0.0f) return 1.0f;
    const ImPlot3DPoint scale = plot->GetBoxScale();
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < 8; ++i) {
        const ImPlot3DPoint corner((i & 1 ? 0.5 : -0.5) * scale.x, (i & 2 ? 0.5 : -0.5) * scale.y,
                                   (i & 4 ? 0.5 : -0.5) * scale.z);
        const ImPlot3DPoint q = plot->Rotation * corner;
        mx = std::max(mx, std::fabs(q.x));
        my = std::max(my, std::fabs(q.y));
    }
    if (mx <= 0.0 || my <= 0.0) return 1.0f;
    const double want = std::min(fill * size.x / (2.0 * mx), fill * size.y / (2.0 * my));
    return (float)std::clamp(want / (std::min(size.x, size.y) / 1.8), 0.5, 4.0);
}

void draw_points2d(BlueprintPanelView& v, const ImRect& c, const BlueprintLook& L) {
    const PreparedPanel& p = v.data;
    const PreparedPoints& P = p.points;
    const float key = points_key_width(P, L);
    const ImRect plot(c.Min, ImVec2(c.Max.x - key, c.Max.y));
    push_plot_style(L);
    const ImPlotFlags flags = plot_flags(false) | (selection_input(v, plot) ? ImPlotFlags_NoInputs : 0);
    if (ImPlot::BeginPlot("##blueprint.points", plot.GetSize(), flags)) {
        ImPlot::SetupAxes(label_or_null(p.x_label), label_or_null(p.y_label));
        if (v.fit_frames > 0) {
            double x0, x1, y0, y1;
            const std::vector<double> xs(P.x.begin(), P.x.end()), ys(P.y.begin(), P.y.end());
            if (fit_limits(xs, false, 0.04, &x0, &x1) && fit_limits(ys, false, 0.04, &y0, &y1))
                ImPlot::SetupAxesLimits(x0, x1, y0, y1, ImPlotCond_Always);
        }
        // Squares of the live views' size, drawn over the plot area.
        const float base = caliper_live_views::point_size_px((uint64_t)P.x.size(), L.text_scale);
        ImPlot::PushPlotClipRect();
        ImDrawList* dl = ImPlot::GetPlotDrawList();
        for (size_t i = 0; i < P.x.size(); ++i) {
            const ImVec2 q = ImPlot::PlotToPixels(P.x[i], P.y[i]);
            const float h = 0.5f * base * (P.scale.empty() ? 1.0f : P.scale[i]);
            const ImU32 col = P.rgba.empty() ? L.flat_point : (ImU32)P.rgba[i];
            dl->AddRectFilled(ImVec2(q.x - h, q.y - h), ImVec2(q.x + h, q.y + h), col);
        }
        ImPlot::PopPlotClipRect();
        // A dummy item keeps ImPlot's fit and hover working with the points.
        ImPlotSpec none;
        none.Flags = ImPlotItemFlags_NoLegend | ImPlotItemFlags_NoFit;
        ImPlot::PlotDummy("##points", none);
        selection_gesture(v, L, true);
        if (v.blueprint_panel && v.instruments) draw_plot_annotations(*v.blueprint_panel, *v.instruments);   // blueprint_annotations.h
        ImPlot::EndPlot();
    }
    pop_plot_style();
    if (key > 0.0f) draw_points_key(P, ImRect(ImVec2(plot.Max.x + 4.0f, c.Min.y), c.Max), L);
    draw_class_legend(P, c, L);
}

// A right press on a 3-D points panel's box, which ImPlot3D turns from the first point of motion
// (as a scene panel's camera moves, live/camera_drag.h): after BeginPlot, before the box takes its
// input, the press saves the turn, and a release whose pointer stayed within the click's tolerance
// puts it back before the box draws. The second press of a double right click, which starts the
// box's own animation to a reset or a plane, and a press while that animation runs keep the turn
// they leave, as does a press whose box something else turned meanwhile.
void turn_press_begin(BlueprintPanelView& v, ImPlot3DPlot* box, const ImRect& plot) {
    v.box_rect[0] = plot.Min.x, v.box_rect[1] = plot.Min.y, v.box_rect[2] = plot.GetWidth(), v.box_rect[3] = plot.GetHeight();
    if (!box) return;
    const ImGuiIO& io = ImGui::GetIO();
    const ImPlot3DQuat& q = box->Rotation;
    auto same = [&](const double t[4]) { return q.x == t[0] && q.y == t[1] && q.z == t[2] && q.w == t[3]; };
    if (ImGui::IsMouseClicked(ImGuiMouseButton_Right) && ImGui::IsWindowHovered() &&
        ImGui::IsMouseHoveringRect(plot.Min, plot.Max)) {
        v.turn_down = true;
        v.turn_restorable = !ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Right);
        v.turn_max_d2 = 0.0f;
        v.turn_press[0] = q.x, v.turn_press[1] = q.y, v.turn_press[2] = q.z, v.turn_press[3] = q.w;
        for (int i = 0; i < 4; ++i) v.box_turn[i] = v.turn_press[i];
    }
    if (!v.turn_down) return;
    if (!same(v.box_turn) || box->AnimationTime > 0.0f) v.turn_restorable = false;
    if (ImGui::IsMousePosValid()) {
        const float dx = io.MousePos.x - io.MouseClickedPos[ImGuiMouseButton_Right].x;
        const float dy = io.MousePos.y - io.MouseClickedPos[ImGuiMouseButton_Right].y;
        v.turn_max_d2 = std::max(v.turn_max_d2, dx * dx + dy * dy);
    }
    if (ImGui::IsMouseReleased(ImGuiMouseButton_Right)) {
        if (v.turn_restorable && caliper_live_views::camera_press_is_click(v.turn_max_d2))
            box->Rotation = ImPlot3DQuat(v.turn_press[0], v.turn_press[1], v.turn_press[2], v.turn_press[3]);
        v.turn_down = false;
    }
}

void turn_press_end(BlueprintPanelView& v, const ImPlot3DPlot* box) {
    if (!box) return;
    if (v.turn_down && box->AnimationTime > 0.0f) v.turn_restorable = false;
    v.box_turn[0] = box->Rotation.x, v.box_turn[1] = box->Rotation.y, v.box_turn[2] = box->Rotation.z;
    v.box_turn[3] = box->Rotation.w;
}

void draw_points3d(BlueprintPanelView& v, const ImRect& c, const BlueprintLook& L) {
    const PreparedPanel& p = v.data;
    const PreparedPoints& P = p.points;
    const float key = points_key_width(P, L);
    const ImRect plot(c.Min, ImVec2(c.Max.x - key, c.Max.y));
    push_plot3d_style(L);
    ImGui::PushFont(L.mono, L.mono_size);   // the box's ticks are drawn at a slant; a step larger
    ImPlot3D::PushStyleVar(ImPlot3DStyleVar_ViewScaleFactor, 1.0f);
    if (ImPlot3D::BeginPlot("##blueprint.points3d", plot.GetSize(),
                            ImPlot3DFlags_NoTitle | ImPlot3DFlags_NoLegend | ImPlot3DFlags_NoMouseText |
                                ImPlot3DFlags_NoMenus)) {
        ImPlot3D::SetupAxes(label_or_null(p.x_label), label_or_null(p.y_label), label_or_null(p.z_label));
        // The box fills the panel, leaving room for its ticks and labels, as
        // it is turned: the cloud fills its view on opening and on resize.
        ImPlot3D::GetStyle().ViewScaleFactor = points3d_view_factor(plot.GetSize(), 0.84f);
        if (v.fit_frames > 0) {
            double x0, x1, y0, y1, z0, z1;
            const std::vector<double> xs(P.x.begin(), P.x.end()), ys(P.y.begin(), P.y.end()), zs(P.z.begin(), P.z.end());
            if (fit_limits(xs, false, 0.02, &x0, &x1) && fit_limits(ys, false, 0.02, &y0, &y1) &&
                fit_limits(zs, false, 0.02, &z0, &z1))
                ImPlot3D::SetupAxesLimits(x0, x1, y0, y1, z0, z1, ImPlot3DCond_Always);
        }
        ImPlot3DPlot* box = ImPlot3D::GetCurrentPlot();
        turn_press_begin(v, box, plot);
        const float base = caliper_live_views::point_size_px((uint64_t)P.x.size(), L.text_scale);
        ImPlot3DSpec points;
        points.Marker = ImPlot3DMarker_Square;
        points.MarkerSize = 0.5f * base;
        points.FillAlpha = 1.0f;
        points.LineWeight = 0.0f;
        std::vector<ImU32> cols;
        std::vector<float> sizes;
        if (!P.rgba.empty()) {
            cols.assign(P.rgba.begin(), P.rgba.end());
            points.MarkerFillColors = cols.data();
            points.MarkerLineColors = cols.data();
        } else {
            points.MarkerFillColor = points.MarkerLineColor = ImGui::ColorConvertU32ToFloat4(L.flat_point);
        }
        if (!P.scale.empty()) {
            sizes.resize(P.scale.size());
            for (size_t i = 0; i < sizes.size(); ++i) sizes[i] = 0.5f * base * P.scale[i];
            points.MarkerSizes = sizes.data();
        }
        ImPlot3D::PlotScatter("##points", P.x.data(), P.y.data(), P.z.data(), (int)P.x.size(), points);
        ImPlot3D::EndPlot();
        turn_press_end(v, box);
    }
    ImPlot3D::PopStyleVar();
    ImGui::PopFont();
    pop_plot3d_style();
    if (key > 0.0f) draw_points_key(P, ImRect(ImVec2(plot.Max.x + 4.0f, c.Min.y), c.Max), L);
    draw_class_legend(P, c, L);
}

void draw_table(BlueprintPanelView& v, const ImRect& c, const BlueprintLook& L) {
    const PreparedTable& T = v.data.table;
    const int ncols = (int)std::min<size_t>(T.columns.size(), 64);
    if (ncols <= 0) return;
    // Each column as wide as its head and its widest cell among the first
    // rows, the columns together at the left, and the width they leave empty
    // on the right: a register's columns sit side by side.
    const float pad = std::round(18.0f * L.text_scale);
    const ImVec2 cell = ImGui::GetStyle().CellPadding;
    std::vector<float> widths((size_t)ncols);
    float total = 0.0f;
    for (int i = 0; i < ncols; ++i) {
        float w = text_size(L.ui, L.small_size, T.columns[(size_t)i]).x * 1.25f + 10.0f * L.text_scale;
        for (size_t r = 0; r < std::min<size_t>(T.cells.size(), 200); ++r)
            w = std::max(w, text_size(L.mono, L.mono_size, T.cells[r][(size_t)i]).x);
        widths[(size_t)i] = std::round(w + pad);
        total += widths[(size_t)i] + 2.0f * cell.x;
    }
    // Whole rows: the head and as many rows as fit, so the last row shown is
    // never cut by the panel's edge.
    const float row = sternbild::metric::row;
    const float avail = c.GetHeight();
    const int fit = std::max(0, (int)std::floor((avail - row) / row));
    const bool scrolls = (size_t)fit < T.cells.size();
    const float height = std::min(avail, row * (float)(1 + std::min<size_t>((size_t)fit, T.cells.size())) + 1.0f);
    const float width = std::min(c.GetWidth(), total + (scrolls ? ImGui::GetStyle().ScrollbarSize : 0.0f));
    ImGui::SetCursorScreenPos(c.Min);
    if (sternbild::begin_table("##blueprint.table", ncols, ImVec2(width, height), ImGuiTableFlags_SizingFixedFit)) {
        for (int i = 0; i < ncols; ++i) {
            const std::string head = (T.numeric[(size_t)i] ? ">" : "") + T.columns[(size_t)i];
            ImGui::TableSetupColumn(head.c_str(), ImGuiTableColumnFlags_WidthFixed, widths[(size_t)i]);
        }
        ImGui::TableSetupScrollFreeze(0, 1);
        sternbild::table_header_row();
        // A column that a series also draws carries its colour key: a swatch
        // beside its head.
        if (v.key) {
            ImGuiTable* table = ImGui::GetCurrentTable();
            ImDrawList* dl = ImGui::GetWindowDrawList();
            const float sw = std::round(7.0f * L.text_scale);
            for (int i = 0; i < ncols && table; ++i) {
                ImU32 col;
                if (!v.key->find(T.columns[(size_t)i], &col)) continue;
                const ImGuiTableColumn& tc = table->Columns[i];
                std::string upper = T.columns[(size_t)i];
                for (char& ch : upper) ch = (char)std::toupper((unsigned char)ch);
                const float size = sternbild::font_size::ui_small;
                const float lw = sternbild::text_tracked_width(sternbild::fonts().ui, size, upper.c_str(),
                                                               sternbild::metric::tracking * size);
                const float cy = std::round((table->RowPosY1 + table->RowPosY2) * 0.5f);
                const float x = T.numeric[(size_t)i] ? tc.WorkMaxX - lw - sw - 6.0f : tc.WorkMinX + lw + 6.0f;
                dl->AddRectFilled(ImVec2(x, cy - sw * 0.5f), ImVec2(x + sw, cy + sw * 0.5f), col);
            }
        }
        ImGui::PushFont(L.mono, L.mono_size);
        ImGuiListClipper clip;
        clip.Begin((int)T.cells.size(), row);
        while (clip.Step()) {
            for (int r = clip.DisplayStart; r < clip.DisplayEnd; ++r) {
                ImGui::TableNextRow(ImGuiTableRowFlags_None, row);
                const auto& row = T.cells[(size_t)r];
                for (int i = 0; i < ncols; ++i) {
                    ImGui::TableNextColumn();
                    const std::string& s = row[(size_t)i];
                    if (T.numeric[(size_t)i]) {
                        const float w = ImGui::CalcTextSize(s.c_str()).x;
                        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - w));
                    }
                    ImGui::TextUnformatted(s.c_str());
                }
            }
        }
        ImGui::PopFont();
        sternbild::end_table();
    }
}

void draw_text(BlueprintPanelView& v, const ImRect& c, const BlueprintLook& L) {
    const PreparedText& X = v.data.text;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float y = c.Min.y;
    // A bound text: formatted at each frame from the values at the cursor
    // (blueprint_annotations.h), with the bound value as its field `value`.
    if (X.bound && v.blueprint_panel && v.blueprint_panel->options.bound_text) {
        static const BlueprintLiveHost no_session;
        const BlueprintLiveHost& host = v.instruments ? *v.instruments : no_session;
        std::map<std::string, nlohmann::json> extra;
        if (v.blueprint_panel->bind.count("value")) extra["value"] = X.value_json;
        const std::string t = blueprint_bound_text_string(*v.blueprint_panel->options.bound_text, host, extra);
        if (!X.text.empty()) {
            text_at(dl, L.ui, L.ui_size, ImVec2(c.Min.x, y), L.secondary, fit_text(L.ui, L.ui_size, X.text, c.GetWidth()));
            y += L.ui_size + 6.0f * L.text_scale;
        }
        const float big = std::round(L.mono_size * 1.6f);
        text_at(dl, L.mono, big, ImVec2(c.Min.x, y), L.text, fit_text(L.mono, big, t, c.GetWidth()));
        return;
    }
    if (!X.text.empty()) {
        ImFont* f = font_or_current(L.ui);
        const float size = std::round(L.ui_size * (X.has_value ? 1.0f : 1.25f));
        const float wrap = std::min(c.GetWidth(), f->CalcTextSizeA(size, FLT_MAX, 0.0f, "0").x * 80.0f);
        dl->AddText(f, size, ImVec2(c.Min.x, y), X.has_value ? L.secondary : L.text, X.text.c_str(), nullptr, wrap);
        y += f->CalcTextSizeA(size, FLT_MAX, wrap, X.text.c_str()).y + 8.0f * L.text_scale;
    }
    if (X.has_value) {
        const float big = std::round(L.mono_size * 2.6f);
        const std::string t = fit_text(L.mono, big, X.value, c.GetWidth());
        text_at(dl, L.mono, big, ImVec2(c.Min.x, y), L.text, t);
    }
}

void draw_state(const PanelState& st, const ImRect& c, const BlueprintLook& L) {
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

// Sternbild progress or error overlay inside a panel's content rectangle:
// replaces empty/placeholder content when opaque, or floats in a framed plate
// card over a translucent scrim while existing content updates.
void draw_progress_overlay(const PanelProgress& prog, const ImRect& c, const BlueprintLook& L) {
    if (!prog.active || c.GetWidth() < 16.0f || c.GetHeight() < 16.0f) return;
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
                const double t = std::max(0.0, ImGui::GetTime());
                const float phase = static_cast<float>(0.5 - 0.5 * std::cos(t * 2.4));
                const float seg = std::max(28.0f * s, std::round(bar_w * 0.30f));
                const float sx0 = b0.x + phase * std::max(0.0f, bar_w - seg);
                dl->AddRectFilled(ImVec2(sx0, b0.y), ImVec2(std::min(b1.x, sx0 + seg), b1.y), L.accent);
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

ImU32 BlueprintColorKey::color(const std::string& name) {
    auto it = index_.find(name);
    if (it == index_.end()) it = index_.emplace(name, index_.size()).first;
    return blueprint_palette_color(it->second);
}

bool BlueprintColorKey::find(const std::string& name, ImU32* out) const {
    const auto it = index_.find(name);
    if (it == index_.end()) return false;
    *out = blueprint_palette_color(it->second);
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

SessionPanelSource::SessionPanelSource(caliper_builder::Session& session, caliper_builder::ResolveLimits limits)
    : session_(session), limits_(limits) {}

// What references and kept steps read now: the session's values, its kept
// steps and its cursor.
static caliper_builder::ChainContext session_chain(caliper_builder::Session& session) {
    const caliper_builder::CursorState c = session.history().cursor();
    return caliper_builder::ChainContext{&session.values(), &session.history(), c.step, c.live};
}

PanelData SessionPanelSource::resolve(const blueprint::Blueprint& s, std::string_view panel_id) {
    const auto displayed = session_.displayed_open_blueprint();
    if (displayed && displayed->blueprint == s) return session_.resolve_displayed(panel_id);
    const auto open = session_.open_blueprint();
    if (open && open->blueprint == s) return session_.resolve(panel_id);
    const caliper_builder::ChainContext chain = session_chain(session_);
    return caliper_builder::resolve_panel(s, panel_id, session_.store(), limits_, &session_.data_sources(), &chain);
}

uint64_t SessionPanelSource::revision() const { return session_.catalog().revision(); }

uint64_t SessionPanelSource::generation(const blueprint::Blueprint& s, std::string_view panel_id) {
    const caliper_builder::ChainContext chain = session_chain(session_);
    return caliper_builder::panel_generation(s, panel_id, session_.data_sources(), &chain);
}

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
        std::snprintf(buf, sizeof buf, "frame_ms <= %.1f ms, memory <= 8 MiB, steps <= 100,000", info.frame_ms);
        info.limits_summary = buf;
    } else {
        info.frame_ms = piece.draw ? piece.draw->frame_ms.value_or(blueprint::piece_limits::kFrameMsDefault)
                                   : blueprint::piece_limits::kFrameMsDefault;
        const std::uint32_t mem_mb = piece.draw
                                         ? piece.draw->memory_mb.value_or(blueprint::piece_limits::kDrawMemoryMbDefault)
                                         : blueprint::piece_limits::kDrawMemoryMbDefault;
        char buf[160];
        std::snprintf(buf, sizeof buf, "frame_ms <= %.1f ms, memory <= %u MiB", info.frame_ms,
                      static_cast<unsigned>(mem_mb));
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

caliper_ui::UiResourceData decode_ui_resource(const caliper_builder::KeptResource& kr,
                                              const caliper_builder::ResourceVersion& rv) {
    caliper_ui::UiResourceData rd;
    rd.step = rv.step;
    rd.count = rv.count;
    rd.stride = rv.stride;
    rd.width = rv.width;
    rd.height = rv.height;
    rd.fields.reserve(kr.fields.size());
    for (const caliper_builder::ResourceField& rf : kr.fields) rd.fields.push_back(rf.name);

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
                for (const caliper_builder::ResourceField& rf : kr.fields) {
                    const ResourceFieldShape shape = resource_field_shape(rf.type);
                    const std::uint64_t end = std::uint64_t(rf.offset) + std::uint64_t(shape.components) * 4;
                    if (shape.components == 0 || end > stride) continue;
                    for (std::uint32_t c = 0; c < shape.components; ++c)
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
    double frame_ms = blueprint::piece_limits::kFrameMsDefault;
    std::optional<double> declared_frame_ms;
    std::vector<blueprint::PieceParam> piece_params;
    caliper_ui::UiDiagnostic refusal;
    std::optional<caliper_ui::UiForeignReviewInfo> foreign_review;
};

const blueprint::Program* find_ui_program(const blueprint::Blueprint& shown, const std::string& panel_id,
                                          const std::string& workspace) {
    const blueprint::Program* fallback = nullptr;
    for (const blueprint::Program& p : shown.programs) {
        if (!p.piece || p.panel.value_or("") != panel_id) continue;
        if (!fallback) fallback = &p;
        const caliper_builder::FoundPiece f = caliper_builder::find_piece(
            caliper_builder::PieceLibrary::builtin(), workspace, shown,
            p.piece->from, p.piece->name, p.piece->version);
        if (!f.error && f.piece.ui.has_value())
            return &p;
    }
    return fallback;
}

ResolvedUiProgram resolve_ui_program(const blueprint::Blueprint& shown, const blueprint::Program& prog,
                                     const std::string& workspace) {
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
        caliper_builder::resolve_blueprint_pin(caliper_builder::PieceLibrary::builtin(), workspace, shown, ref);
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
    out.frame_ms = f.piece.ui->frame_ms.value_or(blueprint::piece_limits::kFrameMsDefault);
    out.piece_params = f.piece.params;
    return out;
}

nlohmann::json read_ui_ref(const blueprint::Reference& r, const caliper_builder::ValueStore* values,
                           const caliper_builder::StepHistory* history) {
    if (r.kind == blueprint::Reference::Kind::state && r.target == blueprint::kCursorState && history) {
        const caliper_builder::CursorState cur = history->cursor();
        const std::string f = r.field.value_or("step");
        if (f == "first") return cur.first;
        if (f == "latest") return cur.latest;
        if (f == "step") return cur.step;
    }
    return values ? values->value(r) : r.fallback;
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

caliper_ui::UiFrameInput build_ui_frame_input(
    const blueprint::Blueprint& shown, const std::string& panel_id,
    const blueprint::Program& prog, const ResolvedUiProgram& resolved,
    const ImRect& content, std::uint64_t frame, bool viewer_only,
    const caliper_builder::ValueStore* values,
    const caliper_builder::StepHistory* history,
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
    input.states = nlohmann::json::object();
    for (const blueprint::StateVar& sv : shown.states) {
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = sv.id;
        nlohmann::json v = values ? values->value(ref) : nlohmann::json();
        if (v.is_null()) v = blueprint::state_initial_value(sv);
        input.states[sv.id] = std::move(v);
    }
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
                return true;
            }
            if (rs.table_rows.is_array()) {
                out->column_names = rs.column_names;
                out->table_rows = &rs.table_rows;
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
    return input;
}

}  // namespace

BlueprintPanelFrame draw_blueprint_panel(BlueprintPanelView& view, const ImRect& rect, const BlueprintLook& L, BlueprintTextures& textures,
                               float band) {
    BlueprintPanelFrame f;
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
    const float hh = blueprint_panel_strip_height(L, view.show_title, rect.GetHeight());
    f.header = ImRect(rect.Min, ImVec2(rect.Max.x, rect.Min.y + hh));
    const float pad = std::round(8.0f * s);
    if (hh > 0.0f) {
        dl->AddRectFilled(f.header.Min, f.header.Max, L.plate);
        dl->AddRectFilled(ImVec2(rect.Min.x, f.header.Max.y - 1.0f), ImVec2(rect.Max.x, f.header.Max.y),
                          view.preview ? L.accent : L.rule_faint);
    }
    const float tag_w = view.preview && hh > 0.0f ? preview_tag_width(L) + std::round(12.0f * s) : 0.0f;
    const float avail = rect.GetWidth() - 2.0f * pad - tag_w;
    const std::string title = hh > 0.0f ? fit_text(L.ui, L.ui_size, view.data.title, avail) : std::string();
    const ImVec2 ts = text_size(L.ui, L.ui_size, title);
    if (!title.empty())
        text_at(dl, L.ui, L.ui_size, ImVec2(rect.Min.x + pad, rect.Min.y + (hh - ts.y) * 0.5f), L.text, title);
    float title_end = rect.Min.x + pad + ts.x;
    if (tag_w > 0.0f && avail > 0.0f) {
        const float th = text_size(L.ui, L.small_size, "P").y;
        preview_tag(dl, L, ImVec2(std::round(title_end + 12.0f * s), std::round(rect.Min.y + (hh - th) * 0.5f)));
        title_end += tag_w;
    }
    // The header's info, or the error that the panel shows over the last good
    // data it keeps.
    const bool held = !view.data.notice.ready();
    if (hh > 0.0f && view.data.state.ready() && (held || !view.data.info.empty())) {
        const float left = title_end + 14.0f * s, right = rect.Max.x - pad;
        const std::string line = held ? view.data.notice.label + "  " + view.data.notice.detail : view.data.info;
        const std::string info = fit_text(L.mono, L.mono_size, line, right - left);
        if (!info.empty()) {
            const ImVec2 is = text_size(L.mono, L.mono_size, info);
            text_at(dl, L.mono, L.mono_size, ImVec2(right - is.x, rect.Min.y + (hh - is.y) * 0.5f),
                    held ? L.accent : L.faint, info);
        }
    }

    // The band an overlay keeps free under the strip, then the content.
    const float bh = std::max(0.0f, std::min(std::round(band), rect.Max.y - f.header.Max.y));
    f.band = ImRect(ImVec2(rect.Min.x, f.header.Max.y), ImVec2(rect.Max.x, f.header.Max.y + bh));
    const float top = f.band.Max.y;
    const float py = std::round(6.0f * s);
    f.content = ImRect(ImVec2(rect.Min.x + pad, top + py), ImVec2(rect.Max.x - pad, rect.Max.y - py));
    if (view.data.primitive == blueprint::Primitive::table) {
        // A table runs to the panel's bottom edge, under the title's margin.
        f.content = ImRect(ImVec2(rect.Min.x + pad, top + 1.0f), ImVec2(rect.Max.x - pad, rect.Max.y));
    }
    if (f.content.GetWidth() < 8.0f || f.content.GetHeight() < 8.0f) return f;

    const bool has_progress = view.progress && view.progress->active;
    if (has_progress && !view.progress->translucent && view.data.primitive != blueprint::Primitive::scene) {
        draw_progress_overlay(*view.progress, f.content, L);
        ImGui::SetCursorScreenPos(f.content.Min);
        ImGui::Dummy(ImVec2(0.0f, 0.0f));
    } else if (!view.data.state.ready()) {
        draw_state(view.data.state, f.content, L);
        if (has_progress) draw_progress_overlay(*view.progress, f.content, L);
        ImGui::SetCursorScreenPos(f.content.Min);
        ImGui::Dummy(ImVec2(0.0f, 0.0f));
    } else {
        ImGui::PushClipRect(f.content.Min, f.content.Max, true);
        ImGui::SetCursorScreenPos(f.content.Min);
        switch (view.data.primitive) {
            case blueprint::Primitive::series: draw_series(view, f.content, L); break;
            case blueprint::Primitive::histogram: draw_histogram(view, f.content, L); break;
            case blueprint::Primitive::heatmap: draw_grid(view, f.content, L, textures, false); break;
            case blueprint::Primitive::image: draw_grid(view, f.content, L, textures, true); break;
            case blueprint::Primitive::points:
                if (view.data.points.three_d) draw_points3d(view, f.content, L);
                else draw_points2d(view, f.content, L);
                break;
            case blueprint::Primitive::table: draw_table(view, f.content, L); break;
            case blueprint::Primitive::text: draw_text(view, f.content, L); break;
            case blueprint::Primitive::scene:
                // The live scene of the attached script; a scene the script
                // does not send shows as an offline source, as a live: source does.
                if (!view.scene || !view.scene(f.content)) {
                    if (!has_progress)
                        draw_state({PanelStateKind::offline, "Source offline",
                                    view.data.scene.empty() ? std::string() : "live:" + view.data.scene},
                                   f.content, L);
                }
                break;
            case blueprint::Primitive::ui:
                if (view.ui) {
                    if (!view.ui(f.content, L))
                        draw_state({PanelStateKind::empty, "No UI piece", ""}, f.content, L);
                } else if (view.instruments && view.instruments->blueprint) {
                    // Offscreen single-panel render (panel.render): run one viewer-only frame.
                    const blueprint::Blueprint& shown = *view.instruments->blueprint;
                    const std::string workspace = current_program_workspace();
                    if (const blueprint::Program* prog = find_ui_program(shown, view.data.id, workspace)) {
                        const ResolvedUiProgram resolved =
                            resolve_ui_program(shown, *prog, workspace);
                        caliper_ui::UiPanelHost host;
                        if (resolved.foreign_review.has_value()) {
                            caliper_ui::UiForeignReviewInfo info = *resolved.foreign_review;
                            info.allow_approve = false;
                            host.set_foreign_review(std::move(info));
                        } else if (!resolved.refusal.ok()) {
                            host.set_refused(resolved.program_id, resolved.refusal);
                        } else {
                            caliper_ui::UiFrameLimits lim;
                            lim.max_frame_ms = std::max(caliper_ui::limits::kRunawayFrameMs, resolved.frame_ms);
                            lim.quality_frame_ms = caliper_ui::limits::kQualityFrameMs;
                            host.set_piece(resolved.program_id, resolved.piece_hash, resolved.source, lim);
                        }
                        const caliper_ui::UiFrameInput input = build_ui_frame_input(
                            shown, view.data.id, *prog, resolved, f.content, 1, /*viewer_only=*/true,
                            view.instruments->values, view.instruments->history, view.data.ui);
                        host.draw(f.content.Min, f.content.Max, input, to_ui_look(L));
                    } else {
                        draw_state({PanelStateKind::empty, "No UI piece", ""}, f.content, L);
                    }
                } else {
                    draw_state({PanelStateKind::empty, "No UI piece", ""}, f.content, L);
                }
                break;
        }
        ImGui::PopClipRect();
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
    std::unique_ptr<caliper_gfx::Backend> gfx;   // owned; null when the view borrows a backend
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

void init_program_host_resolver(ProgramHost* p) {
    // A pin resolves to an inline piece of the blueprint, a piece of the app's workspace or one of
    // the built-in library.
    p->host.set_resolver([p](const blueprint::Blueprint& s, const blueprint::Program& program, blueprint::Piece* out) {
        caliper_draw::Verdict v;
        if (!program.piece) {
            v.code = caliper_builder::programs::kPieceMissing;
            v.message = "The program " + program.id + " pins no piece.";
            return v;
        }
        caliper_builder::FoundPiece f = caliper_builder::resolve_blueprint_pin(
            caliper_builder::PieceLibrary::builtin(),
            p->workspace ? p->workspace() : std::string(), s, *program.piece);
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
void give_program_cursor(ProgramHost& p, const caliper_builder::StepHistory* history) {
    if (!history) return;
    const caliper_builder::CursorState c = history->cursor();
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
                            caliper_builder::StepHistory* history,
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

caliper_live_views::SceneView* BlueprintRuntime::entity_view(const std::string& panel_id) {
    auto it = scenes_->entities.find(panel_id);
    if (it == scenes_->entities.end()) return nullptr;
    EntityPanel& ep = *it->second;
    if (!ep.view && ep.notice.empty()) {
        caliper_gfx::Backend* backend = nullptr;
        const caliper_gfx::ProgramDesc* programs = nullptr;
        std::string why;
        bool ok = false;
        if (scene_layer_) {
            ok = scene_layer_(&ep.gfx, &backend, &programs, &why);
        } else {
            CaliperCore* core = core_ ? core_() : nullptr;
            if (!core) return nullptr;   // live session not attached yet: retry once it attaches
            ok = caliper_live_views::open_layer(core, "scenes", &ep.gfx, &backend, &programs, &why);
        }
        if (ok) {
            auto view = std::make_unique<caliper_live_views::SceneView>(*backend, programs);
            if (view->init(&why)) {
                view->set_box_fit(true);
                ep.view = std::move(view);
            }
        }
        if (!ep.view) {
            ep.gfx.reset();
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

bool BlueprintRuntime::camera_area(const std::string& panel_id, float x, float y) const {
    auto inside = [x, y](const float r[4]) {
        return r[2] > 0.0f && r[3] > 0.0f && x >= r[0] && y >= r[1] && x < r[0] + r[2] && y < r[1] + r[3];
    };
    float r[4];
    if (scene_rect(panel_id, r) && inside(r)) return true;
    const auto it = entries_.find(panel_id);
    return it != entries_.end() && it->second.view.data.primitive == blueprint::Primitive::points &&
           it->second.view.data.points.three_d && inside(it->second.view.box_rect);
}

bool BlueprintRuntime::points_turn(const std::string& panel_id, double q[4]) const {
    const auto it = entries_.find(panel_id);
    if (it == entries_.end() || it->second.view.data.primitive != blueprint::Primitive::points ||
        !it->second.view.data.points.three_d)
        return false;
    for (int i = 0; i < 4; ++i) q[i] = it->second.view.box_turn[i];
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
                        if (kv.second.selection.has_value()) {
                            record_cleared_panel(meta[kv.first].selection_owner_panel);
                            kv.second.selection.reset();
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
                        if (snap.selection.has_value()) {
                            record_cleared_panel(meta[w.space].selection_owner_panel);
                            snap.selection.reset();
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
            if (!snap.selection.has_value() || !same_pick_key_set(*snap.selection, pk)) {
                ++snap.version;
                ++meta[sp].selection_version;
                ++global_version;
                snap.selection_seq = ++next_seq;
                changed = true;
            }
            pk.version = snap.version;
            snap.selection = std::move(pk);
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
                            if (kv.second.hovered.has_value()) {
                                record_cleared_owner(meta[kv.first].hover_owner_panel);
                                kv.second.hovered.reset();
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
                        if (snap.hovered.has_value()) {
                            record_cleared_owner(meta[hw.space].hover_owner_panel);
                            snap.hovered.reset();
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
                if (!snap.hovered.has_value() || !same_pick_key_set(*snap.hovered, pk)) {
                    ++snap.version;
                    ++meta[sp].hover_version;
                    ++global_version;
                    snap.hover_seq = ++next_seq;
                    changed = true;
                }
                pk.version = snap.version;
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
    // isolated_host and scene_backend MUST be declared before scene_host so owned
    // SceneViews release their DrawFeed and Backend handles before teardown.
    std::unique_ptr<ProgramHost> isolated_host;
    std::string isolated_workspace;
    std::unique_ptr<caliper_gfx::Backend> scene_backend;
    caliper_live_views::UiSceneHost scene_host;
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
    std::vector<ForeignPieceApproval> pending_foreign_approvals;
    std::string last_interacted_ui_panel;
    bool last_interacted_control = false;
    DrawLinkEvents last_draw_links;
    std::uint64_t frame_counter = 0;
    std::uint64_t blueprint_gen = 0;

    ProgramHost& active_program_host() {
        return isolated_host ? *isolated_host : program_host();
    }
    std::string active_workspace() const {
        return !isolated_workspace.empty() ? isolated_workspace : current_program_workspace();
    }

    ~UiPanelStates() {
        scene_host.reset();
        scene_backend.reset();
        isolated_host.reset();
    }
};

BlueprintRuntime::BlueprintRuntime(BlueprintTextures& textures)
    : textures_(textures), scenes_(std::make_unique<SceneStates>()), ui_states_(std::make_unique<UiPanelStates>()) {
    ui_states_->scene_host.set_backend_opener(
        [this](caliper_gfx::Backend** out_gfx, const caliper_gfx::ProgramDesc** out_programs) -> bool {
            std::string why;
            if (scene_layer_) {
                return scene_layer_(&ui_states_->scene_backend, out_gfx, out_programs, &why);
            }
            CaliperCore* core = core_ ? core_() : nullptr;
            if (!core) return false;
            return caliper_live_views::open_layer(core, "scenes", &ui_states_->scene_backend, out_gfx, out_programs, &why);
        });
    ui_states_->scene_host.set_draw_feed_resolver([this](const std::string& panel_id) {
        return ui_states_->active_program_host().host.feed(panel_id);
    });
    ui_states_->scene_host.set_panel_scene_resolver(
        [this](const std::string& scene_panel_id) -> caliper_live_views::UiSceneHost::BorrowedScene {
            return {scene_view_of(scene_panel_id), ui_states_->active_program_host().host.feed(scene_panel_id)};
        });
    ui_states_->scene_host.set_live_scene_resolver(
        [this](const std::string& live_name) -> caliper_live_views::SceneView* {
            CaliperCore* core = core_ ? core_() : nullptr;
            return core ? caliper_live_views::scene_view(core, live_name.c_str()) : nullptr;
        });
    ui_states_->scene_host.set_before_draw_hook([this]() {
        give_program_cursor(ui_states_->active_program_host(), history_);
    });
}

void BlueprintRuntime::set_isolated(std::string workspace) {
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
    ui_states_->scene_host.reset();
    ui_states_->isolated_workspace = std::move(workspace);
    ui_states_->isolated_host = std::make_unique<ProgramHost>();
    std::string ws = ui_states_->isolated_workspace;
    ui_states_->isolated_host->workspace = [ws]() {
        return !ws.empty() ? ws : current_program_workspace();
    };
    init_program_host_resolver(ui_states_->isolated_host.get());
    if (values_ || history_) set_instrument_state(values_, history_);
    if (events_) ui_states_->isolated_host->host.set_events(events_);
    if (blueprint_) ui_states_->isolated_host->host.reconcile(*blueprint_);
}

bool BlueprintRuntime::has_pending_scene_pick() const {
    if (ui_states_ && ui_states_->scene_host.has_pending_click_pick()) return true;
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
    return out;
}

std::uint64_t BlueprintRuntime::picks_version() const {
    return ui_states_ ? ui_states_->key_spaces.global_version : 0;
}

void BlueprintRuntime::set_scene_layer(SceneLayer layer) {
    if (ui_states_) {
        ui_states_->scene_host.reset();
        ui_states_->scene_host.set_backend(nullptr, nullptr);
        ui_states_->scene_backend.reset();
    }
    scene_layer_ = std::move(layer);
}

caliper_live_views::SceneView* BlueprintRuntime::ui_viewport_scene(
    const std::string& panel_id,
    const std::string& viewport_id) const {
    return ui_states_ ? ui_states_->scene_host.viewport_scene(panel_id, viewport_id) : nullptr;
}

void BlueprintRuntime::set_instruments(caliper_builder::EventSink* events, caliper_builder::RunControl* run) {
    events_ = events;
    run_ = run;
    ProgramHost& ph = ui_states_->active_program_host();
    if (events) ph.host.set_events(events);       // the programs' draw events
    if (events && !ui_states_->isolated_host) ph.events_owner = this;
}

void BlueprintRuntime::set_instrument_state(caliper_builder::ValueStore* values, caliper_builder::StepHistory* history) {
    values_ = values;
    history_ = history;
    ProgramHost& ph = ui_states_->active_program_host();
    if ((values || history) && !ui_states_->isolated_host) ph.state_owner = this;
    // The programs' params follow their references, and their resources come from the history.
    caliper_draw::DrawHost& programs = ph.host;
    programs.set_evaluate(values ? caliper_draw::DrawHost::Evaluate(
                                       [values](const blueprint::Reference& r) { return values->value(r); })
                                 : nullptr);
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
                          out->bytes = (*held)->data();
                          out->size = (*held)->size();
                          if (epoch) *epoch = 0;
                          return true;
                      })
                : nullptr);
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
    BlueprintLiveHost h;
    h.events = events_;
    h.run = run_;
    h.values = values_;
    h.history = history_;
    h.blueprint = shown;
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
        if (!core || scene.empty()) return false;
        ProgramHost& ph = ui_states_->active_program_host();
        give_program_cursor(ph, history_);
        sync_program_pick(ph, panel, values_);
        const std::string id = "##blueprint.scene." + panel;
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
                                                      scenes_->by_panel[panel],
                                                      sink) == caliper_live_views::SceneRectResult::drawn;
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
        ui_states_->scene_host.reset();
        ui_states_->scene_backend.reset();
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
    if (blueprint_ && *blueprint_ == s) return;
    ui_states_->active_program_host().host.reconcile(s);   // the programs of its scene panels
    // A panel whose fragment or sources changed is resolved again; sources
    // are shared, so any change of a source marks every panel.
    const bool sources_changed = !blueprint_ || blueprint_->sources != s.sources;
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
    for (auto& e : entries_) textures_.release(e.second.view.texture);
    entries_.clear();
    ui_states_->scene_host.reset();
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
    ++ui_states_->blueprint_gen;
    blueprint_.reset();
    layout_ = {};
}

void BlueprintRuntime::set_source(BlueprintPanelSource* source) {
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
    textures_.release(e.view.texture);
    e.view.texture = nullptr;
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
    if (!data.error) e.last_good = data;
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

void BlueprintRuntime::set_preview(const blueprint::Panel& panel, const PanelData& data, const blueprint::Blueprint* blueprint) {
    Entry& e = previews_[panel.id];
    e.panel = panel;
    prepare(e, data, blueprint);
}

void BlueprintRuntime::clear_preview(const std::string& panel_id) {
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
}

const PreparedPanel* BlueprintRuntime::prepared(const std::string& panel_id) const {
    auto it = entries_.find(panel_id);
    return it == entries_.end() || it->second.stale ? nullptr : &it->second.view.data;
}

std::optional<caliper_ui::UiPanelDrawOutput> BlueprintRuntime::ui_panel_output(const std::string& panel_id) const {
    auto it = ui_states_->outputs.find(panel_id);
    if (it == ui_states_->outputs.end()) return std::nullopt;
    return it->second;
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

void BlueprintRuntime::draw_tabs(const BlueprintLayoutTabs& t, const BlueprintLook& L) {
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
        if (!e->view.data.state.ready() || e->view.data.info.empty()) break;
        const float right = b.x - std::round(8.0f * s);
        const std::string info = fit_text(L.mono, L.mono_size, e->view.data.info, right - left);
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
    for (auto& e : blueprint_preview_entries_) textures_.release(e.second.view.texture);
    blueprint_preview_entries_.clear();
    blueprint_preview_.reset();
    blueprint_preview_added_.clear();
    ++ui_states_->blueprint_gen;
}

void BlueprintRuntime::draw(const ImRect& area, const BlueprintLook& L) {
    textures_.collect();
    ui_states_->pending_writes.clear();
    ui_states_->pending_picks.clear();
    ui_states_->pending_cursor_writes.clear();
    ui_states_->pending_commands.clear();
    ui_states_->pending_foreign_approvals.clear();
    ui_states_->foreign_approve_rects.clear();
    ui_states_->last_draw_links = DrawLinkEvents{};
    ++ui_states_->frame_counter;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    // The rules between the panels: the area in the rule colour, which the
    // panels leave showing in the gaps of the layout.
    dl->AddRectFilled(area.Min, area.Max, L.rule);
    layout_ = {};
    if (!blueprint_) return;
    // The blueprint shown: the open one, or a preview of the whole blueprint.
    const blueprint::Blueprint& shown = blueprint_preview_ ? *blueprint_preview_ : *blueprint_;
    // The instruments' keys and the transport's play, once a frame
    // (blueprint_shortcuts.h, blueprint_transport.h).
    BlueprintLiveHost instruments = instrument_host(&shown);
    const bool shortcuts_changed = handle_instrument_keys(shown, instruments);
    const bool transport_keys_changed = handle_transport_keys(shown, instruments);
    ui_states_->last_draw_links.shortcuts_changed = shortcuts_changed;
    ui_states_->last_draw_links.transport_keys_changed = transport_keys_changed;
    tick_transport(instruments, ImGui::GetIO().DeltaTime);
    const std::optional<blueprint::LayoutNode> root = caliper_builder::effective_layout(shown);
    if (!root) {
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
                for (const blueprint::Program& p : shown.programs) {
                    if (!p.piece || p.panel.value_or("") != lp.id) continue;
                    const blueprint::PieceRef& ref = *p.piece;
                    const caliper_builder::FoundPiece fp = caliper_builder::resolve_blueprint_pin(
                        caliper_builder::PieceLibrary::builtin(), workspace, shown, ref);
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
        float band = 0.0f;
        if (reserve_) {
            BlueprintPanelFrame pre;
            pre.id = lp.id;
            pre.rect = r;
            pre.header = ImRect(r.Min, ImVec2(r.Max.x, r.Min.y + blueprint_panel_strip_height(L, e.view.show_title, r.GetHeight())));
            pre.band = ImRect(pre.header.GetBL(), pre.header.GetBR());
            pre.preview = preview;
            band = reserve_(pre);
        }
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
            if (e.view.data.primitive == blueprint::Primitive::ui) {
                e.view.ui = [this, &shown, panel_id = lp.id, panel_preview = e.view.preview, &ui_data = e.view.data.ui,
                             out_changed, out_cursor_changed](
                                const ImRect& content, const BlueprintLook& look) -> bool {
                    const std::string workspace = ui_states_->active_workspace();
                    const blueprint::Program* prog = find_ui_program(shown, panel_id, workspace);
                    if (!prog) {
                        ui_states_->hosts.erase(panel_id);
                        ui_states_->outputs.erase(panel_id);
                        ui_states_->cache.erase(panel_id);
                        return false;
                    }
                    const blueprint::PieceRef& ref = *prog->piece;
                    const std::string cache_key =
                        prog->id + "\x1f" + ref.name + "@" + std::to_string(ref.version) + "\x1f" +
                        blueprint::piece_from_name(ref.from) + "\x1f" + ref.hash + "\x1f" + workspace + "\x1f" +
                        std::to_string(ui_states_->blueprint_gen) + (panel_preview ? "\x1f" "1" : "\x1f" "0");
                    UiPanelStates::CacheEntry& ce = ui_states_->cache[panel_id];
                    if (ce.key != cache_key) {
                        ce.resolved = resolve_ui_program(shown, *prog, workspace);
                        ce.key = cache_key;
                    }
                    std::unique_ptr<caliper_ui::UiPanelHost>& host = ui_states_->hosts[panel_id];
                    if (!host) host = std::make_unique<caliper_ui::UiPanelHost>();
                    const float fb_scale =
                        ImGui::GetIO().DisplayFramebufferScale.x > 0.0f ? ImGui::GetIO().DisplayFramebufferScale.x : 1.0f;
                    ui_states_->scene_host.set_pixel_scale(fb_scale);
                    host->set_scene_provider(&ui_states_->scene_host);
                    if (ce.resolved.foreign_review.has_value()) {
                        caliper_ui::UiForeignReviewInfo info = *ce.resolved.foreign_review;
                        info.allow_approve = !panel_preview;
                        host->set_foreign_review(std::move(info));
                    } else if (!ce.resolved.refusal.ok()) {
                        host->set_refused(ce.resolved.program_id, ce.resolved.refusal);
                    } else {
                        caliper_ui::UiFrameLimits lim;
                        lim.max_frame_ms = std::max(caliper_ui::limits::kRunawayFrameMs, ce.resolved.frame_ms);
                        lim.quality_frame_ms = caliper_ui::limits::kQualityFrameMs;
                        host->set_piece(ce.resolved.program_id, ce.resolved.piece_hash, ce.resolved.source, lim);
                    }
                    std::map<std::string, caliper_ui::UiKeySpaceSnapshot> read_key_spaces;
                    std::map<std::string, caliper_ui::UiPickData> prior_implicit_hovers;
                    ui_states_->key_spaces.build_read_snapshot(panel_id, &read_key_spaces, &prior_implicit_hovers);
                    const nlohmann::json* hovered = nullptr;
                    if (const auto hit = ui_states_->last_hovered.find(panel_id); hit != ui_states_->last_hovered.end()) {
                        bool omit_legacy_hover = false;
                        if (hit->second.is_object()) {
                            const std::string hsp =
                                (hit->second.contains("space") && hit->second["space"].is_string())
                                    ? hit->second["space"].get<std::string>()
                                    : std::string("default");
                            if (prior_implicit_hovers.count(hsp) > 0) omit_legacy_hover = true;
                        }
                        if (!omit_legacy_hover) hovered = &hit->second;
                    }
                    const caliper_ui::UiFrameInput input = build_ui_frame_input(
                        shown, panel_id, *prog, ce.resolved, content, ui_states_->frame_counter,
                        /*viewer_only=*/panel_preview, values_, history_, ui_data, hovered,
                        &read_key_spaces, ui_states_->key_spaces.global_version,
                        ui_states_->key_spaces.next_seq, &ui_states_->key_spaces.panel_selection_space,
                        &prior_implicit_hovers);

                    // Flush same-frame state.set / picks.* / cursor.* writes before
                    // scene.finish() renders any [draw] programs or keyed scene marks on
                    // this UI panel so uniforms and auto-highlights reflect same-frame updates.
                    ui_states_->scene_host.set_key_spaces(&input.key_spaces);
                    std::size_t pre_flushed_states = 0;
                    std::size_t pre_flushed_picks = 0;
                    std::size_t pre_flushed_hovers = 0;
                    std::optional<caliper_ui::UiCursorWrite> last_flushed_cursor;
                    auto same_cursor_write = [](const caliper_ui::UiCursorWrite& a, const caliper_ui::UiCursorWrite& b) {
                        return a.kind == b.kind &&
                               a.step == b.step &&
                               a.delta == b.delta &&
                               a.live == b.live &&
                               a.playing == b.playing &&
                               a.speed == b.speed;
                    };
                    ui_states_->scene_host.set_before_draw_hook([this, panel_id]() {
                        ProgramHost& ph = ui_states_->active_program_host();
                        give_program_cursor(ph, history_);
                        sync_program_pick(ph, panel_id, values_);
                    });
                    if (!input.viewer_only) {
                        ui_states_->scene_host.set_pre_render_writes_ex_hook(
                            [this, &shown, panel_id, out_changed, out_cursor_changed,
                             &pre_flushed_states, &pre_flushed_picks, &pre_flushed_hovers,
                             &last_flushed_cursor, same_cursor_write](
                                const std::string& /*pid*/,
                                const std::vector<caliper_ui::UiStateWrite>& sws,
                                const std::vector<caliper_ui::UiPickWrite>& pws,
                                const std::vector<caliper_ui::UiHoverWrite>& hws,
                                const std::vector<caliper_ui::UiCursorWrite>& cws) {
                                if (values_ != nullptr && sws.size() > pre_flushed_states) {
                                    std::vector<caliper_ui::UiStateWrite> slice(
                                        sws.begin() + static_cast<std::ptrdiff_t>(pre_flushed_states), sws.end());
                                    if (apply_ui_state_writes(&shown, slice, values_, events_) && out_changed)
                                        *out_changed = true;
                                    pre_flushed_states = sws.size();
                                }
                                if (pws.size() > pre_flushed_picks) {
                                    for (std::size_t i = pre_flushed_picks; i < pws.size(); ++i) {
                                        std::vector<std::string> cleared_panels;
                                        if (ui_states_->key_spaces.apply_pick_write(panel_id, pws[i], &cleared_panels) &&
                                            out_changed)
                                            *out_changed = true;
                                        if (values_ != nullptr &&
                                            apply_ui_pick_write(ui_states_->active_program_host(), panel_id, pws[i],
                                                                values_, events_, cleared_panels, &shown) &&
                                            out_changed)
                                            *out_changed = true;
                                    }
                                    pre_flushed_picks = pws.size();
                                }
                                if (hws.size() > pre_flushed_hovers) {
                                    std::vector<std::string> cleared_hover_owners;
                                    if (ui_states_->key_spaces.apply_hover_writes(
                                            panel_id, hws, pre_flushed_hovers, /*is_final_frame_flush=*/false,
                                            &cleared_hover_owners) &&
                                        out_changed) {
                                        *out_changed = true;
                                    }
                                    for (const std::string& owner : cleared_hover_owners)
                                        ui_states_->last_hovered.erase(owner);
                                    pre_flushed_hovers = hws.size();
                                }
                                if (history_ != nullptr && !cws.empty()) {
                                    const caliper_ui::UiCursorWrite& latest = cws.back();
                                    const bool already = last_flushed_cursor.has_value() &&
                                                         same_cursor_write(*last_flushed_cursor, latest);
                                    if (!already) {
                                        if (apply_ui_cursor_writes(ui_states_->active_program_host(), cws, history_, values_, events_)) {
                                            if (out_changed) *out_changed = true;
                                            if (out_cursor_changed) *out_cursor_changed = true;
                                        }
                                        last_flushed_cursor = latest;
                                    }
                                }
                            });
                    } else {
                        ui_states_->scene_host.set_pre_render_writes_ex_hook(nullptr);
                    }
                    ui_states_->scene_host.set_pre_render_writes_hook(nullptr);

                    caliper_ui::UiPanelDrawOutput out = host->draw(content.Min, content.Max, input, to_ui_look(look));
                    ui_states_->scene_host.set_key_spaces(nullptr);
                    ui_states_->scene_host.set_pre_render_writes_ex_hook(nullptr);
                    ui_states_->scene_host.set_pre_render_writes_hook(nullptr);

                    if (ce.resolved.foreign_review.has_value()) {
                        for (const auto& w : out.widgets) {
                            if (w.label == "Approve piece") {
                                ui_states_->foreign_approve_rects[panel_id] = ImRect(
                                    ImVec2(w.rect[0], w.rect[1]), ImVec2(w.rect[0] + w.rect[2], w.rect[1] + w.rect[3]));
                            }
                        }
                        if (out.foreign_approved && !panel_preview && !ce.resolved.piece_hash_hex.empty()) {
                            ui_states_->pending_foreign_approvals.push_back(
                                ForeignPieceApproval{blueprint::program_target(*prog), ce.resolved.piece_hash_hex});
                        }
                    }
                    if (!input.viewer_only) {
                        if (values_ != nullptr) {
                            if (out.state_writes.size() > pre_flushed_states) {
                                std::vector<caliper_ui::UiStateWrite> tail(
                                    out.state_writes.begin() + static_cast<std::ptrdiff_t>(pre_flushed_states),
                                    out.state_writes.end());
                                if (apply_ui_state_writes(&shown, tail, values_, events_) && out_changed)
                                    *out_changed = true;
                            }
                        } else {
                            for (const auto& w : out.state_writes) ui_states_->pending_writes.push_back(w);
                        }
                        if (out.pick_writes.size() > pre_flushed_picks) {
                            for (std::size_t i = pre_flushed_picks; i < out.pick_writes.size(); ++i) {
                                const caliper_ui::UiPickWrite& pw = out.pick_writes[i];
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
                        } else if (out.pick_writes.empty() && pre_flushed_picks == 0 && out.pick_write.has_value()) {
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
                                    panel_id, out.hover_writes, pre_flushed_hovers, /*is_final_frame_flush=*/true,
                                    &cleared_hover_owners) &&
                                out_changed) {
                                *out_changed = true;
                            }
                            for (const std::string& owner : cleared_hover_owners)
                                ui_states_->last_hovered.erase(owner);
                        }
                        if (history_ != nullptr) {
                            if (!out.cursor_writes.empty()) {
                                const caliper_ui::UiCursorWrite& latest = out.cursor_writes.back();
                                const bool already = last_flushed_cursor.has_value() &&
                                                     same_cursor_write(*last_flushed_cursor, latest);
                                if (!already && apply_ui_cursor_writes(ui_states_->active_program_host(), out.cursor_writes, history_, values_, events_)) {
                                    if (out_changed) *out_changed = true;
                                    if (out_cursor_changed) *out_cursor_changed = true;
                                }
                            }
                        } else {
                            for (const auto& cw : out.cursor_writes) ui_states_->pending_cursor_writes.push_back(cw);
                        }
                        for (const auto& cmd : out.commands)
                            ui_states_->pending_commands.push_back(UiPanelCommand{panel_id, prog->id, cmd});
                    }
                    if (out.hover_pick.has_value())
                        ui_states_->last_hovered[panel_id] = caliper_ui::ui_pick_data_to_json(*out.hover_pick);
                    else
                        ui_states_->last_hovered.erase(panel_id);
                    ui_states_->outputs[panel_id] = std::move(out);
                    return true;
                };
            }
            BlueprintPanelFrame f = draw_blueprint_panel(e.view, r, L, textures_, band);
            e.view.ui = nullptr;
            ui_states_->last_draw_links.panel_rects[lp.id] = f.rect;
            ui_states_->last_draw_links.panel_content_rects[lp.id] = f.content;
            const bool ui_already_reviewing =
                e.view.data.primitive == blueprint::Primitive::ui &&
                ui_states_->foreign_approve_rects.count(lp.id) != 0;
            if (scene_review && !ui_already_reviewing && f.content.GetWidth() >= 8.0f && f.content.GetHeight() >= 8.0f) {
                caliper_ui::UiForeignReviewInfo info = scene_review->info;
                info.allow_approve = !e.view.preview;
                std::vector<caliper_ui::UiWidgetRect> review_widgets;
                const bool approved = caliper_ui::draw_ui_foreign_review_card(
                    f.content.Min, f.content.Max, info, to_ui_look(L), &review_widgets);
                for (const auto& w : review_widgets) {
                    if (w.label == "Approve piece") {
                        ui_states_->foreign_approve_rects[lp.id] = ImRect(
                            ImVec2(w.rect[0], w.rect[1]), ImVec2(w.rect[0] + w.rect[2], w.rect[1] + w.rect[3]));
                    }
                }
                if (approved && !e.view.preview && !scene_review->sha256.empty()) {
                    ui_states_->pending_foreign_approvals.push_back(
                        ForeignPieceApproval{scene_review->target, scene_review->sha256});
                }
            }
            if (e.view.blueprint_panel) draw_panel_overlays(*e.view.blueprint_panel, f.content, L, instruments);   // blueprint_annotations.h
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
    const bool any_mouse_down = io.MouseDown[0] || io.MouseDown[1] || io.MouseDown[2];
    const bool any_mouse_released = io.MouseReleased[0] || io.MouseReleased[1] || io.MouseReleased[2];
    const bool drag_hold = any_mouse_down || any_mouse_released;
    auto rect_contains_mouse = [&](const BlueprintRect& br) -> bool {
        if (!valid_mouse) return false;
        return io.MousePos.x >= br.x && io.MousePos.x <= br.right() &&
               io.MousePos.y >= br.y && io.MousePos.y <= br.bottom();
    };

    // If the pointer is inside a control leaf (or dragging/releasing one), run controls in Pass 0 so
    // control edits update every UI and non-UI panel on the same frame.
    const bool holding_ui_panel = drag_hold && !ui_states_->last_interacted_ui_panel.empty();
    bool pointer_in_control = drag_hold && ui_states_->last_interacted_control;
    if (!pointer_in_control && !holding_ui_panel) {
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

    std::vector<std::size_t> ui_indices;
    for (std::size_t i = 0; i < layout_.panels.size(); ++i) {
        if (is_ui_panel(layout_.panels[i])) ui_indices.push_back(i);
    }
    // Prioritize whichever UI panel currently contains the pointer (or held the active drag/release)
    // so bidirectional UI-to-UI state/pick/cursor links always propagate on the same frame.
    std::string priority_ui_panel;
    if (holding_ui_panel) {
        priority_ui_panel = ui_states_->last_interacted_ui_panel;
    } else if (!pointer_in_control) {
        for (std::size_t idx : ui_indices) {
            if (rect_contains_mouse(layout_.panels[idx].rect)) {
                priority_ui_panel = layout_.panels[idx].id;
                ui_states_->last_interacted_ui_panel = priority_ui_panel;
                break;
            }
        }
        if (!drag_hold && priority_ui_panel.empty()) {
            ui_states_->last_interacted_ui_panel.clear();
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

    // Clear any stale implicit hover owned by a UI panel that no longer holds the pointer
    // (or active drag) so hover-leave reaches every sibling panel on the exact same frame.
    const std::vector<std::string> stale_hover_owners = ui_states_->key_spaces.clear_stale_implicit_hovers(
        [&](const std::string& owner_id) -> bool {
            if (holding_ui_panel && ui_states_->last_interacted_ui_panel == owner_id)
                return true;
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
    bool pending_cursor_changed = false;
    for (std::size_t k = 0; k < ui_indices.size(); ++k) {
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
    }
    if (needs_update) {
        mark_non_ui_stale(pending_cursor_changed);
        update_only(&layout_);
    }

    for (const auto& t : layout_.tabs) draw_tabs(t, L);

    // Pass 2: draw all non-UI panels (and controls when not already drawn in Pass 0)
    // with updated values, cursor, and resolved data.
    const auto draw_statuses = !shown.programs.empty() ? ui_states_->active_program_host().host.status()
                                                       : std::map<std::string, caliper_draw::DrawStatus>{};
    for (const auto& lp : layout_.panels) {
        if (is_ui_panel(lp)) continue;
        if (lp.control && pointer_in_control) continue;
        draw_layout_panel(lp, draw_statuses, nullptr, nullptr);
    }
    if (any_mouse_released && !any_mouse_down) {
        ui_states_->last_interacted_control = false;
        ui_states_->last_interacted_ui_panel.clear();
    }
}

struct OffscreenUiSession::Impl {
    const blueprint::Blueprint& blueprint;
    std::string panel_id;
    const PreparedUi& ui_data;
    caliper_builder::ValueStore* values = nullptr;
    caliper_builder::StepHistory* history = nullptr;
    const blueprint::Program* prog = nullptr;
    ResolvedUiProgram resolved;
    std::uint64_t frame_counter = 0;
    caliper_ui::UiPanelDrawOutput last_output;

    // Declared in strict reverse destruction order:
    // ui_host -> scene_host (owned SceneViews) -> draw_host -> gfx.
    std::unique_ptr<caliper_gfx::Backend> gfx;
    std::unique_ptr<caliper_draw::DrawHost> draw_host;
    caliper_live_views::UiSceneHost scene_host;
    caliper_ui::UiPanelHost ui_host;

    Impl(const blueprint::Blueprint& bp,
         std::string pid,
         const PreparedUi& data,
         caliper_builder::ValueStore* vals,
         caliper_builder::StepHistory* hist,
         void* native_device,
         void* native_queue,
         std::string workspace_override)
        : blueprint(bp), panel_id(std::move(pid)), ui_data(data), values(vals), history(hist) {
        const std::string workspace = workspace_override.empty() ? current_program_workspace() : workspace_override;
        prog = find_ui_program(blueprint, panel_id, workspace);
        if (!prog) return;
        resolved = resolve_ui_program(blueprint, *prog, workspace);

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
                caliper_builder::PieceLibrary::builtin(), workspace, s, *program.piece);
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
                    out->bytes = (*held)->data();
                    out->size = (*held)->size();
                    if (epoch) *epoch = 0;
                    return true;
                });
            const caliper_builder::CursorState c = history->cursor();
            draw_host->set_cursor({c.step, c.latest, c.live, 0});
        }
        draw_host->reconcile(blueprint);

#if defined(__APPLE__)
        if (native_device && native_queue) {
            gfx = caliper_gfx::make_metal_backend(native_device, native_queue);
            if (gfx) {
                scene_host.set_backend(gfx.get(), caliper_gfx::shaders::kMetalPrograms);
                scene_host.set_draw_feed_resolver([this](const std::string& pid_req) {
                    return draw_host ? draw_host->feed(pid_req) : nullptr;
                });
            }
        }
#else
        (void)native_device;
        (void)native_queue;
#endif

        ui_host.set_scene_provider(&scene_host);
        if (resolved.foreign_review.has_value()) {
            caliper_ui::UiForeignReviewInfo info = *resolved.foreign_review;
            info.allow_approve = false;
            ui_host.set_foreign_review(std::move(info));
        } else if (!resolved.refusal.ok()) {
            ui_host.set_refused(resolved.program_id, resolved.refusal);
        } else {
            caliper_ui::UiFrameLimits lim;
            lim.max_frame_ms = std::max(caliper_ui::limits::kRunawayFrameMs, resolved.frame_ms);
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
    caliper_builder::StepHistory* history,
    void* native_device,
    void* native_queue,
    std::string workspace)
    : impl_(std::make_unique<Impl>(blueprint, panel_id, ui_data, values, history, native_device, native_queue,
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
