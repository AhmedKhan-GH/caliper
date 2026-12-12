#include "ui_piece/ui_imgui_internal.h"
#include "live/camera_click.h"
#include <implot3d_internal.h>

#include "scene/scene_palette.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/ui_recovery.h"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace caliper_ui {
namespace {

constexpr int kPlotStyleColorCount = 11;

void pop_plot_style(bool& plot_pushed_font, bool& plot_pushed_colormap, int& pushed_colors, int& pushed_vars) {
    if (plot_pushed_font) {
        ImGui::PopFont();
        plot_pushed_font = false;
    }
    if (plot_pushed_colormap) {
        ImPlot::PopColormap();
        plot_pushed_colormap = false;
    }
    if (pushed_vars > 0) {
        ImPlot::PopStyleVar(pushed_vars);
        pushed_vars = 0;
    }
    if (pushed_colors > 0) {
        ImPlot::PopStyleColor(pushed_colors);
        pushed_colors = 0;
    }
}

void setup_plot_log_ticks(ImAxis axis, double lo, double hi) {
    if (!(lo > 0.0) || !(hi > lo))
        return;
    const int d0 = static_cast<int>(std::floor(std::log10(lo)));
    const int d1 = static_cast<int>(std::ceil(std::log10(hi)));
    const bool decades_only = (d1 - d0) > 4;
    std::vector<double> vals;
    std::vector<std::string> texts;
    for (int d = d0; d <= d1 && vals.size() < 160; ++d) {
        for (int m = 1; m <= 9; ++m) {
            const double t = m * std::pow(10.0, d);
            if (t < lo || t > hi)
                continue;
            const bool label = decades_only ? (m == 1) : (m == 1 || m == 2 || m == 5);
            if (decades_only && d1 - d0 > 12 && m != 1)
                continue;
            vals.push_back(t);
            if (label) {
                char buf[32];
                std::snprintf(buf, sizeof buf, "%.4g", t == 0.0 ? 0.0 : t);
                texts.emplace_back(buf);
            } else {
                texts.emplace_back();
            }
        }
    }
    if (vals.empty())
        return;
    std::vector<const char*> ptrs;
    ptrs.reserve(texts.size());
    for (const std::string& t : texts)
        ptrs.push_back(t.c_str());
    ImPlot::SetupAxisTicks(axis, vals.data(), static_cast<int>(vals.size()), ptrs.data());
}

ImPlotMarker marker_from_name(std::string_view name) {
    if (name == "none") return ImPlotMarker_None;
    if (name == "circle") return ImPlotMarker_Circle;
    if (name == "square") return ImPlotMarker_Square;
    if (name == "diamond") return ImPlotMarker_Diamond;
    if (name == "up") return ImPlotMarker_Up;
    if (name == "down") return ImPlotMarker_Down;
    if (name == "left") return ImPlotMarker_Left;
    if (name == "right") return ImPlotMarker_Right;
    if (name == "cross") return ImPlotMarker_Cross;
    if (name == "plus") return ImPlotMarker_Plus;
    if (name == "asterisk") return ImPlotMarker_Asterisk;
    return ImPlotMarker_None;
}

// Vertices and indices that ImPlot emits for one marker (RenderMarkers in third_party/implot/implot_items.cpp):
// a fill of n points costs n vertices and (n - 2) * 3 indices, and an outline of m points costs m / 2 * 4
// vertices and m / 2 * 6 indices.
std::size_t implot_marker_bytes(ImPlotMarker marker, bool fill, bool line) {
    int fill_points = 10;  // ImPlotMarker_Auto cycles markers; the circle is the largest.
    int line_points = 20;
    switch (marker) {
        case ImPlotMarker_Square:
        case ImPlotMarker_Diamond: fill_points = 4; line_points = 8; break;
        case ImPlotMarker_Up:
        case ImPlotMarker_Down:
        case ImPlotMarker_Left:
        case ImPlotMarker_Right: fill_points = 3; line_points = 6; break;
        case ImPlotMarker_Asterisk: fill_points = 0; line_points = 6; break;
        case ImPlotMarker_Plus:
        case ImPlotMarker_Cross: fill_points = 0; line_points = 4; break;
        default: break;
    }
    std::size_t vtx = 0;
    std::size_t idx = 0;
    if (fill && fill_points >= 3) {
        vtx += static_cast<std::size_t>(fill_points);
        idx += static_cast<std::size_t>(fill_points - 2) * 3;
    }
    if (line) {
        vtx += static_cast<std::size_t>(line_points / 2) * 4;
        idx += static_cast<std::size_t>(line_points / 2) * 6;
    }
    return vtx * sizeof(ImDrawVert) + idx * sizeof(ImDrawIdx);
}

// The cheapest marker: one filled square with no outline, which ImPlot draws as one quad.
void apply_compact_markers(ImPlotSpec& im) {
    im.Marker = ImPlotMarker_Square;
    im.MarkerLineColor = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
}

ImPlotSpec make_implot_style(const UiPlotSpec& s) {
    ImPlotSpec im;
    if (s.color.has_value())
        im.LineColor = ImGui::ColorConvertU32ToFloat4(static_cast<ImU32>(*s.color));
    if (s.line_weight.has_value())
        im.LineWeight = *s.line_weight;
    if (s.fill_color.has_value())
        im.FillColor = ImGui::ColorConvertU32ToFloat4(static_cast<ImU32>(*s.fill_color));
    if (s.fill_alpha.has_value())
        im.FillAlpha = *s.fill_alpha;
    if (!s.marker.empty())
        im.Marker = marker_from_name(s.marker);
    if (s.marker_size.has_value())
        im.MarkerSize = *s.marker_size;
    if (s.compact_markers && im.Marker != ImPlotMarker_None)
        apply_compact_markers(im);
    return im;
}

ImDrawList* acquire_canvas_draw_list(
    bool has_canvas,
    const ImVec2& clip_min,
    const ImVec2& clip_max) {
    if (!has_canvas || clip_max.x <= clip_min.x || clip_max.y <= clip_min.y)
        return nullptr;
    return ImGui::GetWindowDrawList();
}

void restore_window_clip_rect() {
    ImGuiContext* g = ImGui::GetCurrentContext();
    if (!g || !g->CurrentWindow)
        return;
    ImGuiWindow* win = g->CurrentWindow;
    if (win->DrawList && !win->DrawList->_ClipRectStack.empty())
        win->ClipRect = win->DrawList->_ClipRectStack.back();
}

}  // namespace

// ---- ImPlot series & queries -----------------------------------------------

bool ImGuiUiBackend::plot_begin(std::string_view title, const UiPlotOptions& opts) {
    before_item();

    const std::string title_str(title);
    const ImU32 ground = look_.ground ? look_.ground : sternbild::col::ground;
    const ImU32 deep = look_.deep ? look_.deep : sternbild::col::deep;
    const ImU32 plate = look_.plate ? look_.plate : sternbild::col::plate;
    const ImU32 rule = look_.rule ? look_.rule : sternbild::col::rule;
    const ImU32 rule_faint = look_.rule_faint ? look_.rule_faint : sternbild::col::rule_faint;
    const ImU32 text = look_.text ? look_.text : sternbild::col::parchment;
    const ImU32 secondary = look_.secondary ? look_.secondary : sternbild::col::secondary;
    const ImU32 faint = look_.faint ? look_.faint : sternbild::col::faint;
    const ImU32 line = look_.line ? look_.line : sternbild::col::parchment;
    const float s = (look_.text_scale > 0.0f && std::isfinite(look_.text_scale)) ? look_.text_scale : 1.0f;

    plot_pushed_colors_ = 0;
    plot_pushed_vars_ = 0;
    plot_pushed_colormap_ = false;
    plot_pushed_font_ = false;

    if (opts.panel_style) {
        ImPlot::PushStyleColor(ImPlotCol_FrameBg, IM_COL32_BLACK_TRANS);
        ImPlot::PushStyleColor(ImPlotCol_PlotBg, deep);
        ImPlot::PushStyleColor(ImPlotCol_PlotBorder, rule);
        ImPlot::PushStyleColor(ImPlotCol_LegendBg, sternbild::with_alpha(ground, 230));
        ImPlot::PushStyleColor(ImPlotCol_LegendBorder, rule);
        ImPlot::PushStyleColor(ImPlotCol_LegendText, secondary);
        ImPlot::PushStyleColor(ImPlotCol_InlayText, secondary);
        ImPlot::PushStyleColor(ImPlotCol_AxisText, faint);
        ImPlot::PushStyleColor(ImPlotCol_AxisGrid, rule_faint);
        ImPlot::PushStyleColor(ImPlotCol_AxisTick, rule);
        plot_pushed_colors_ = 10;

        ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(4.0f * s, 6.0f * s));
        ImPlot::PushStyleVar(ImPlotStyleVar_LabelPadding, ImVec2(5.0f * s, 4.0f * s));
        ImPlot::PushStyleVar(ImPlotStyleVar_MajorTickLen, ImVec2(4.0f * s, 4.0f * s));
        ImPlot::PushStyleVar(ImPlotStyleVar_MinorTickLen, ImVec2(2.0f * s, 2.0f * s));
        ImPlot::PushStyleVar(ImPlotStyleVar_FitPadding, ImVec2(0.0f, 0.0f));
        ImPlot::PushStyleVar(ImPlotStyleVar_LegendPadding, ImVec2(8.0f * s, 8.0f * s));
        ImPlot::PushStyleVar(ImPlotStyleVar_LegendInnerPadding, ImVec2(6.0f * s, 4.0f * s));
        plot_pushed_vars_ = 7;

        plot_pushed_font_ = (look_.mono_font != nullptr);
        if (plot_pushed_font_) {
            const float mono_sz = (look_.mono_size > 1.0f ? look_.mono_size : ImGui::GetFontSize()) - 1.0f;
            ImGui::PushFont(look_.mono_font, std::max(8.0f, mono_sz));
        }
    } else {
        ImPlot::PushStyleColor(ImPlotCol_PlotBg, ground);
        ImPlot::PushStyleColor(ImPlotCol_FrameBg, ground);
        ImPlot::PushStyleColor(ImPlotCol_PlotBorder, rule_faint);
        ImPlot::PushStyleColor(ImPlotCol_AxisGrid, rule_faint);
        ImPlot::PushStyleColor(ImPlotCol_AxisTick, rule);
        ImPlot::PushStyleColor(ImPlotCol_AxisText, secondary);
        ImPlot::PushStyleColor(ImPlotCol_LegendBg, sternbild::with_alpha(plate, 235));
        ImPlot::PushStyleColor(ImPlotCol_LegendBorder, rule_faint);
        ImPlot::PushStyleColor(ImPlotCol_LegendText, text);
        ImPlot::PushStyleColor(ImPlotCol_TitleText, text);
        ImPlot::PushStyleColor(ImPlotCol_InlayText, secondary);
        plot_pushed_colors_ = kPlotStyleColorCount;

        ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(4.0f, 6.0f));
        ImPlot::PushStyleVar(ImPlotStyleVar_LabelPadding, ImVec2(5.0f, 4.0f));
        ImPlot::PushStyleVar(ImPlotStyleVar_MajorTickLen, ImVec2(4.0f, 4.0f));
        ImPlot::PushStyleVar(ImPlotStyleVar_MinorTickLen, ImVec2(2.0f, 2.0f));
        ImPlot::PushStyleVar(ImPlotStyleVar_FitPadding, ImVec2(0.0f, 0.05f));
        plot_pushed_vars_ = 5;

        constexpr const char* kSeriesCmapName = "__caliper_sternbild_series";
        std::array<ImU32, 13> series_cols{};
        series_cols[0] = line;
        for (std::size_t i = 0; i < 12; ++i)
            series_cols[i + 1] = static_cast<ImU32>(theme_series_color(i + 1));

        ImPlotColormap series_cmap = ImPlot::GetColormapIndex(kSeriesCmapName);
        if (series_cmap == -1) {
            series_cmap = ImPlot::AddColormap(
                kSeriesCmapName,
                series_cols.data(),
                static_cast<int>(series_cols.size()),
                /*qual=*/true);
        } else if (ImPlotContext* pctx = ImPlot::GetCurrentContext()) {
            auto& cdata = pctx->ColormapData;
            if (series_cmap >= 0 && series_cmap < cdata.Count &&
                cdata.GetKeyCount(series_cmap) == static_cast<int>(series_cols.size())) {
                bool dirty = false;
                const int key_off = cdata.KeyOffsets[series_cmap];
                for (int i = 0; i < static_cast<int>(series_cols.size()); ++i) {
                    const ImU32 want = series_cols[static_cast<std::size_t>(i)];
                    if (cdata.Keys[key_off + i] != want) {
                        cdata.Keys[key_off + i] = want;
                        dirty = true;
                    }
                }
                if (dirty)
                    cdata.RebuildTables();
            }
        }
        plot_pushed_colormap_ = (series_cmap != -1);
        if (plot_pushed_colormap_)
            ImPlot::PushColormap(series_cmap);

        plot_pushed_font_ = (look_.ui_font != nullptr);
        if (plot_pushed_font_) {
            const float ui_sz = look_.ui_size > 0.0f ? look_.ui_size : ImGui::GetFontSize();
            ImGui::PushFont(look_.ui_font, ui_sz);
        }
    }

    const float w = (opts.width == 0.0f) ? -1.0f : opts.width;
    const float h = (opts.height <= 0.0f) ? 180.0f : opts.height;
    ImPlotFlags flags = ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect;
    if (opts.panel_style)
        flags |= ImPlotFlags_NoTitle | ImPlotFlags_NoMouseText;
    if (opts.legend.has_value() && !*opts.legend)
        flags |= ImPlotFlags_NoLegend;
    if (opts.no_inputs)
        flags |= ImPlotFlags_NoInputs;

    const bool opened = ImPlot::BeginPlot(title_str.c_str(), ImVec2(w, h), flags);
    if (!opened) {
        pop_plot_style(plot_pushed_font_, plot_pushed_colormap_, plot_pushed_colors_, plot_pushed_vars_);
        return false;
    }

    auto& plot = *ImPlot::GetCurrentPlot();
    if (plot_appearance_history_ && plot.Items.GetItemCount() == 0) {
        const auto saved = plot_appearance_history_->find({plot_body_id_, plot.ID});
        if (saved != plot_appearance_history_->end()) {
            // BeginItem assigns an automatic color only to a new item.
            // Restore the identities before the first item registers.
            plot.Items.ColormapIdx = saved->second.colormap_index;
            plot.Items.MarkerIdx = saved->second.marker_index;
            for (const auto& value : saved->second.items) {
                ImPlotItem& item = *plot.Items.GetOrAddItem(value.id);
                item.ID = value.id;
                item.Color = value.color;
                item.Marker = value.marker;
                item.Show = value.show;
            }
        }
    }

    const char* x_lbl = opts.x_label.empty() ? nullptr : opts.x_label.c_str();
    const char* y_lbl = opts.y_label.empty() ? nullptr : opts.y_label.c_str();
    const ImPlotAxisFlags x_flags =
        (!opts.x_min.has_value() && opts.auto_fit_x) ? ImPlotAxisFlags_AutoFit : ImPlotAxisFlags_None;
    const ImPlotAxisFlags y_flags =
        (!opts.y_min.has_value() && opts.auto_fit_y) ? ImPlotAxisFlags_AutoFit : ImPlotAxisFlags_None;
    ImPlot::SetupAxes(x_lbl, y_lbl, x_flags, y_flags);

    if (opts.x_log)
        ImPlot::SetupAxisScale(ImAxis_X1, ImPlotScale_Log10);
    if (opts.y_log)
        ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
    if (opts.panel_style && opts.legend.value_or(true))
        ImPlot::SetupLegend(ImPlotLocation_NorthEast);
    if (opts.log_ticks_x) {
        const double lo = opts.log_x_min.value_or(opts.x_min.value_or(0.0));
        const double hi = opts.log_x_max.value_or(opts.x_max.value_or(0.0));
        setup_plot_log_ticks(ImAxis_X1, lo, hi);
    }
    if (opts.log_ticks_y) {
        const double lo = opts.log_y_min.value_or(opts.y_min.value_or(0.0));
        const double hi = opts.log_y_max.value_or(opts.y_max.value_or(0.0));
        setup_plot_log_ticks(ImAxis_Y1, lo, hi);
    }
    if (opts.x_min.has_value() && opts.x_max.has_value())
        ImPlot::SetupAxisLimits(ImAxis_X1, *opts.x_min, *opts.x_max, ImPlotCond_Always);
    if (opts.y_min.has_value() && opts.y_max.has_value())
        ImPlot::SetupAxisLimits(ImAxis_Y1, *opts.y_min, *opts.y_max, ImPlotCond_Always);

    active_plot_title_ = title_str;
    plot_style_active_ = true;
    plot_no_inputs_ = opts.no_inputs;
    plot_tool_active_ = false;
    plot_explicit_x_span_ = (opts.x_min.has_value() && opts.x_max.has_value())
        ? std::optional<double>(std::fabs(*opts.x_max - *opts.x_min))
        : std::nullopt;
    plot_explicit_y_span_ = (opts.y_min.has_value() && opts.y_max.has_value())
        ? std::optional<double>(std::fabs(*opts.y_max - *opts.y_min))
        : std::nullopt;
    plot_pan_suppressed_ = next_plot_suppress_pan_;
    next_plot_suppress_pan_ = false;
    plot_capture_active_ = next_plot_capture_active_;
    next_plot_capture_active_ = false;
    plot_input_map_saved_ = false;
    plot_has_pre_pan_limits_ = false;
    plot_region_id_ = next_region_id_++;

    // Snapshot pre-input axis ranges and optionally suppress ImPlot navigation
    // before GetPlotPos() locks setup and runs ImPlot::UpdateInput().
    ImPlotContext* gp = ImPlot::GetCurrentContext();
    if (gp && gp->CurrentPlot && gp->CurrentPlot->Initialized) {
        plot_pre_pan_x_min_ = gp->CurrentPlot->Axes[ImAxis_X1].Range.Min;
        plot_pre_pan_x_max_ = gp->CurrentPlot->Axes[ImAxis_X1].Range.Max;
        plot_pre_pan_y_min_ = gp->CurrentPlot->Axes[ImAxis_Y1].Range.Min;
        plot_pre_pan_y_max_ = gp->CurrentPlot->Axes[ImAxis_Y1].Range.Max;
        plot_has_pre_pan_limits_ = true;
    }
    if ((plot_pan_suppressed_ || plot_capture_active_) && gp) {
        saved_plot_input_map_ = gp->InputMap;
        plot_input_map_saved_ = true;
        constexpr int kAllMods = ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiMod_Alt | ImGuiMod_Super;
        if (plot_pan_suppressed_) {
            gp->InputMap.PanMod = kAllMods;
            gp->InputMap.SelectMod = kAllMods;
        }
        if (plot_capture_active_) {
            gp->InputMap.ZoomMod = kAllMods;
            gp->InputMap.ZoomRate = 0.0f;
        }
    }

    // Mask ImPlot double-click fit safely while a gesture capture is active
    // without indexing MouseDoubleClicked with a negative button index.
    bool saved_double_click_fit = false;
    int saved_double_click_btn = -1;
    if (plot_capture_active_ && gp && ImGui::GetCurrentContext()) {
        ImGuiIO& io = ImGui::GetIO();
        const int fit_btn = gp->InputMap.Fit;
        if (fit_btn >= 0 && fit_btn < IM_ARRAYSIZE(io.MouseDoubleClicked)) {
            saved_double_click_fit = io.MouseDoubleClicked[fit_btn];
            saved_double_click_btn = fit_btn;
            io.MouseDoubleClicked[fit_btn] = false;
        }
    }

    // Finalize ImPlot layout/axes and bind VectorSurface to the inner plot rectangle.
    const ImVec2 plot_pos = ImPlot::GetPlotPos();
    const ImVec2 plot_size = ImPlot::GetPlotSize();

    if (saved_double_click_btn >= 0 && ImGui::GetCurrentContext())
        ImGui::GetIO().MouseDoubleClicked[saved_double_click_btn] = saved_double_click_fit;

    const ImVec2 rmin = plot_pos;
    const ImVec2 rmax(
        plot_pos.x + std::max(0.0f, plot_size.x),
        plot_pos.y + std::max(0.0f, plot_size.y));

    plot_rect_min_ = rmin;
    plot_rect_max_ = rmax;
    plot_clip_min_ = ImVec2(std::max(rmin.x, panel_min_.x), std::max(rmin.y, panel_min_.y));
    plot_clip_max_ = ImVec2(std::min(rmax.x, panel_max_.x), std::min(rmax.y, panel_max_.y));

    last_canvas_input_ = capture_plot_canvas_input(rmin, rmax);
    canvas_legacy_mode_ = false;
    canvas_vector_finished_ = false;
    canvas_saved_hit_.clear();
    active_surface_kind_ = ActiveSurfaceKind::Plot;

    ImDrawList* raw_dl = ImPlot::GetPlotDrawList();
    ImDrawList* vec_dl =
        (raw_dl && plot_clip_max_.x > plot_clip_min_.x && plot_clip_max_.y > plot_clip_min_.y)
            ? raw_dl
            : nullptr;
    const VectorPointerScreen ptr = make_vector_pointer(rmin, last_canvas_input_);
    vector_surface_.begin(vec_dl, plot_clip_min_, plot_clip_max_, rmin, ptr);
    return true;
}

void ImGuiUiBackend::plot_line(
    std::string_view label,
    const double* xs,
    const double* ys,
    std::size_t count) {
    if (!plot_style_active_ || count == 0 || !xs || !ys)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    const std::string label_str(label);
    ImPlot::PlotLine(label_str.c_str(), xs, ys, static_cast<int>(count));
}

std::size_t ImGuiUiBackend::marker_bytes(const UiPlotSpec& style, bool scatter) const {
    ImPlotMarker marker = style.marker.empty() ? (scatter ? ImPlotMarker_Circle : ImPlotMarker_None)
                                               : marker_from_name(style.marker);
    if (marker == ImPlotMarker_None)
        return 0;
    if (style.compact_markers)
        return implot_marker_bytes(ImPlotMarker_Square, /*fill=*/true, /*line=*/false);
    // An upper bound: ImPlot draws the fill and the outline unless a color or weight hides one.
    return implot_marker_bytes(marker, /*fill=*/true, /*line=*/true);
}

void ImGuiUiBackend::plot_line_ex(
    std::string_view label,
    const double* xs,
    const double* ys,
    std::size_t count,
    const UiPlotSpec& style) {
    if (!plot_style_active_ || count == 0 || !xs || !ys)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    const std::string label_str(label);
    const ImPlotSpec im = make_implot_style(style);
    ImPlot::PlotLine(label_str.c_str(), xs, ys, static_cast<int>(count), im);
}

bool ImGuiUiBackend::plot_is_hovered_zero_lag() const {
    if (!plot_style_active_)
        return false;
    const ImPlotContext* gp = ImPlot::GetCurrentContext();
    const ImPlotPlot* cur_plot = gp ? gp->CurrentPlot : nullptr;
    const ImGuiID plot_id = cur_plot ? cur_plot->ID : 0;
    const ImGuiContext* g = ImGui::GetCurrentContext();
    const bool hovered = ImPlot::IsPlotHovered() || (plot_id != 0 && g && g->HoveredId == plot_id);
    if (!hovered)
        return false;
    const ImGuiIO& io = ImGui::GetIO();
    return ImGui::IsMousePosValid(&io.MousePos) &&
           io.MousePos.x >= plot_clip_min_.x && io.MousePos.x <= plot_clip_max_.x &&
           io.MousePos.y >= plot_clip_min_.y && io.MousePos.y <= plot_clip_max_.y;
}

void ImGuiUiBackend::plot_scatter(
    std::string_view label,
    const double* xs,
    const double* ys,
    std::size_t count,
    const UiPlotSpec& style) {
    if (!plot_style_active_ || count == 0 || !xs || !ys)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    const std::string label_str(label);
    ImPlotSpec im = make_implot_style(style);
    if (style.marker.empty())
        im.Marker = ImPlotMarker_Circle;
    if (style.fill_color.has_value())
        im.MarkerFillColor = ImGui::ColorConvertU32ToFloat4(static_cast<ImU32>(*style.fill_color));
    if (style.compact_markers)
        apply_compact_markers(im);
    ImPlot::PlotScatter(label_str.c_str(), xs, ys, static_cast<int>(count), im);

    if (style.key_space.empty())
        return;

    auto key_for = [&](std::size_t idx) -> UiPickKey {
        if (idx < style.keys.size())
            return style.keys[idx];
        if (style.key.has_value())
            return *style.key;
        return UiPickKey::from_int(static_cast<std::int64_t>(idx));
    };

    const float marker_r = style.marker_size.value_or(4.0f);
    const float hit_r = std::max(8.0f, marker_r + 5.0f);
    const float hit_r2 = hit_r * hit_r;

    std::optional<std::size_t> just_hovered_idx;
    std::optional<std::size_t> just_clicked_idx;
    if (plot_is_hovered_zero_lag() && !plot_tool_active_) {
        const ImGuiIO& io = ImGui::GetIO();
        float best_d2 = hit_r2;
        std::optional<std::size_t> best_i;
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(xs[i]) || !std::isfinite(ys[i]))
                continue;
            const ImVec2 px = ImPlot::PlotToPixels(xs[i], ys[i]);
            if (!std::isfinite(px.x) || !std::isfinite(px.y))
                continue;
            const float dx = px.x - io.MousePos.x;
            const float dy = px.y - io.MousePos.y;
            const float d2 = dx * dx + dy * dy;
            if (d2 <= best_d2) {
                best_d2 = d2;
                best_i = i;
            }
        }
        if (best_i.has_value()) {
            const std::size_t bi = *best_i;
            UiPickData pk;
            pk.key = key_for(bi);
            pk.space = style.key_space;
            pk.panel = panel_id_;
            pk.entity = label_str;
            pk.index = static_cast<std::int64_t>(bi);
            pk.row = static_cast<std::int64_t>(bi);
            pk.x = xs[bi];
            pk.y = ys[bi];
            last_mark_pick_.hover_pick = pk;
            just_hovered_idx = bi;

            const bool clicked = style.selectable &&
                ImGui::IsMouseReleased(ImGuiMouseButton_Left) &&
                !ImGui::IsMouseDragging(ImGuiMouseButton_Left) &&
                !imgui_mouse_dragged_before_release(io, ImGuiMouseButton_Left);
            if (clicked) {
                last_mark_pick_.click_pick = std::move(pk);
                just_clicked_idx = bi;
            }
        }
    }

    if (!style.auto_highlight)
        return;

    ImDrawList* pdl = ImPlot::GetPlotDrawList();
    if (!pdl)
        return;

    ImPlot::PushPlotClipRect();
    for (std::size_t idx = 0; idx < count; ++idx) {
        if (!std::isfinite(xs[idx]) || !std::isfinite(ys[idx]))
            continue;
        const ImVec2 px = ImPlot::PlotToPixels(xs[idx], ys[idx]);
        if (!std::isfinite(px.x) || !std::isfinite(px.y))
            continue;
        draw_key_highlight(pdl, style.key_space, key_for(idx),
            just_hovered_idx.has_value() && *just_hovered_idx == idx,
            just_clicked_idx.has_value() && *just_clicked_idx == idx,
            [&](bool is_hov, bool is_sel) {
                ImU32 ring = 0;
                ImU32 halo = 0;
                mark_highlight_colors(is_hov, is_sel, &ring, &halo);
                if (is_sel) {
                    pdl->AddCircleFilled(px, marker_r + 7.5f, halo, 24);
                    pdl->AddCircle(px, marker_r + 5.0f, ring, 24, 2.6f);
                    pdl->AddCircle(px, marker_r + 7.5f, sternbild::with_alpha(sternbild::col::parchment, 215), 24, 1.2f);
                } else {
                    pdl->AddCircleFilled(px, marker_r + 5.0f, halo, 24);
                    pdl->AddCircle(px, marker_r + 3.0f, ring, 24, 1.8f);
                }
            });
    }
    ImPlot::PopPlotClipRect();
}

namespace {
template <class Emit>
void source_points(const UiPlotSourcePoints& pts, bool three_d, ImU32 uniform_col, Emit emit) {
    if (!pts.source.data || pts.source.byte_len == 0) return;
    const UiRawSource& src = pts.source;
    std::size_t nrows = 0;
    std::size_t ncols = 0;
    if (src.row_stride > 0 && !src.field_offsets.empty()) {
        const std::size_t max_rows = src.byte_len / src.row_stride;
        nrows = (!src.shape.empty() && src.shape[0] > 0)
            ? std::min(static_cast<std::size_t>(src.shape[0]), max_rows)
            : max_rows;
        ncols = src.field_offsets.size();
    } else if (src.shape.size() == 2 && src.shape[0] > 0 && src.shape[1] >= 2) {
        const std::size_t esz = ui_raw_dtype_size(src.dtype);
        if (esz == 0)
            return;
        ncols = static_cast<std::size_t>(src.shape[1]);
        const std::size_t stride = src.row_stride > 0 ? static_cast<std::size_t>(src.row_stride) : ncols * esz;
        nrows = std::min(static_cast<std::size_t>(src.shape[0]), src.byte_len / stride);
    }
    if (nrows == 0 || ncols < 2)
        return;

    auto resolve_col = [&](const UiColumnRef& ref, std::size_t fallback, bool required, std::size_t* out) -> bool {
        if (ref.index_1based.has_value()) {
            const int idx = *ref.index_1based;
            if (idx >= 1 && static_cast<std::size_t>(idx) <= ncols) {
                *out = static_cast<std::size_t>(idx - 1);
                return true;
            }
            return false;
        }
        if (!ref.name.empty()) {
            for (std::size_t i = 0; i < src.column_names.size() && i < ncols; ++i) {
                if (src.column_names[i] == ref.name) {
                    *out = i;
                    return true;
                }
            }
            return false;
        }
        if (required && fallback < ncols) {
            *out = fallback;
            return true;
        }
        return false;
    };

    std::size_t x_col = 0;
    std::size_t y_col = 1;
    if (!resolve_col(pts.x, 0, true, &x_col) || !resolve_col(pts.y, 1, true, &y_col))
        return;
    std::size_t z_col = 2;
    if (three_d && !resolve_col(pts.z, 2, true, &z_col)) return;
    std::size_t color_col = 0;
    const bool has_color_col = pts.color_col.present() && resolve_col(pts.color_col, 0, false, &color_col);
    std::size_t size_col = 0;
    const bool has_size_col = pts.size_col.present() && resolve_col(pts.size_col, 0, false, &size_col);

    auto read_f = [&](std::size_t row, std::size_t col) -> double {
        if (src.row_stride > 0 && col < src.field_offsets.size()) {
            const UiRawDType dt = col < src.field_dtypes.size() ? src.field_dtypes[col] : src.dtype;
            const std::size_t off = row * static_cast<std::size_t>(src.row_stride) + src.field_offsets[col];
            return off + ui_raw_dtype_size(dt) <= src.byte_len ? ui_raw_read_scalar(src.data + off, dt) : 0.0;
        }
        const std::size_t esz = ui_raw_dtype_size(src.dtype);
        const std::size_t stride = src.row_stride > 0 ? static_cast<std::size_t>(src.row_stride) : ncols * esz;
        const std::size_t off = row * stride + col * esz;
        return off + esz <= src.byte_len ? ui_raw_read_scalar(src.data + off, src.dtype) : 0.0;
    };
    auto read_u32 = [&](std::size_t row, std::size_t col) -> std::uint32_t {
        std::size_t off = 0;
        if (src.row_stride > 0 && col < src.field_offsets.size())
            off = row * static_cast<std::size_t>(src.row_stride) + src.field_offsets[col];
        else if (src.row_stride > 0)
            off = row * static_cast<std::size_t>(src.row_stride) + col * 4u;
        else
            off = (row * ncols + col) * 4u;
        if (off + 4u > src.byte_len)
            return 0u;
        std::uint32_t v = 0;
        std::memcpy(&v, src.data + off, 4u);
        return v;
    };

    const std::size_t cap = std::min<std::size_t>(nrows, limits::kSourceScenePointsMax);
    for (std::size_t i = 0; i < cap; ++i) {
        const double x = read_f(i, x_col), y = read_f(i, y_col);
        const double z = three_d ? read_f(i, z_col) : 0.0;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        const float sc = has_size_col ? static_cast<float>(read_f(i, size_col)) : 1.0f;
        emit(x, y, z, has_color_col ? read_u32(i, color_col) : uniform_col,
             std::isfinite(sc) && sc > 0.0f ? sc : 1.0f);
    }
}

// The same normalized box and orthographic scale as the original points panel.
float plot3d_view_factor(const ImVec2& size, const ImPlot3DPlot& plot) {
    const ImPlot3DPoint scale = plot.GetBoxScale();
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < 8; ++i) {
        const ImPlot3DPoint corner((i & 1 ? 0.5 : -0.5) * scale.x, (i & 2 ? 0.5 : -0.5) * scale.y,
                                   (i & 4 ? 0.5 : -0.5) * scale.z);
        const ImPlot3DPoint q = plot.Rotation * corner;
        mx = std::max(mx, std::fabs(q.x));
        my = std::max(my, std::fabs(q.y));
    }
    if (mx <= 0 || my <= 0) return 1.0f;
    const double want = std::min(0.84 * size.x / (2.0 * mx), 0.84 * size.y / (2.0 * my));
    return static_cast<float>(std::clamp(want / (std::min(size.x, size.y) / 1.8), 0.5, 4.0));
}
}  // namespace

void ImGuiUiBackend::plot_scatter_source(std::string_view label, const UiPlotSourcePoints& pts) {
    if (!plot_style_active_) return;
    const float base = pts.size.value_or(5.0f);
    const ImU32 color = pts.color.value_or(look_.flat_point ? look_.flat_point : sternbild::col::flat_point);
    ImPlot::PushPlotClipRect();
    ImDrawList* dl = ImPlot::GetPlotDrawList();
    source_points(pts, false, color, [&](double x, double y, double, ImU32 col, float scale) {
        const ImVec2 q = ImPlot::PlotToPixels(x, y);
        const float h = 0.5f * base * scale;
        dl->AddRectFilled(ImVec2(q.x - h, q.y - h), ImVec2(q.x + h, q.y + h), col);
    });
    ImPlot::PopPlotClipRect();
    ImPlotSpec none;
    none.Flags = ImPlotItemFlags_NoLegend | ImPlotItemFlags_NoFit;
    const std::string label_str = label.empty() ? std::string("##points") : std::string(label);
    ImPlot::PlotDummy(label_str.c_str(), none);
}

void ImGuiUiBackend::plot_scatter3d_source(
    std::string_view label, const UiPlotSourcePoints& pts, const UiPlot3DOptions& opts) {
    if (!plot3d_store) return;
    before_item();
    const ImVec2 size(opts.width > 0 ? opts.width : ImGui::GetContentRegionAvail().x, opts.height);
    if (size.x <= 0 || size.y <= 0) return;
    ImPlot3DContext* previous = ImPlot3D::GetCurrentContext();
    if (!plot3d_store->context) plot3d_store->context = ImPlot3D::CreateContext();
    ImPlot3D::SetCurrentContext(plot3d_store->context);
    ImPlot3D::PushStyleColor(ImPlot3DCol_FrameBg, IM_COL32_BLACK_TRANS);
    ImPlot3D::PushStyleColor(ImPlot3DCol_PlotBg, look_.deep);
    ImPlot3D::PushStyleColor(ImPlot3DCol_PlotBorder, look_.rule);
    ImPlot3D::PushStyleColor(ImPlot3DCol_AxisText, look_.faint);
    ImPlot3D::PushStyleColor(ImPlot3DCol_AxisGrid, look_.rule_faint);
    ImPlot3D::PushStyleColor(ImPlot3DCol_AxisTick, look_.rule);
    ImGui::PushFont(look_.mono_font, look_.mono_size);
    ImPlot3D::PushStyleVar(ImPlot3DStyleVar_ViewScaleFactor, 1.0f);
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const std::string id(label);
    if (ImPlot3D::BeginPlot(id.c_str(), size,
            ImPlot3DFlags_NoTitle | ImPlot3DFlags_NoLegend | ImPlot3DFlags_NoMouseText | ImPlot3DFlags_NoMenus)) {
        auto* box = ImPlot3D::GetCurrentPlot();
        ImPlot3D::SetupAxes(opts.x_label.empty() ? nullptr : opts.x_label.c_str(),
                            opts.y_label.empty() ? nullptr : opts.y_label.c_str(),
                            opts.z_label.empty() ? nullptr : opts.z_label.c_str());
        ImPlot3D::GetStyle().ViewScaleFactor = plot3d_view_factor(size, *box);
        std::vector<float> xs, ys, zs, sizes;
        std::vector<ImU32> colors;
        const float base = 0.5f * pts.size.value_or(5.0f);
        const ImU32 color = pts.color.value_or(look_.flat_point ? look_.flat_point : sternbild::col::flat_point);
        source_points(pts, true, color, [&](double x, double y, double z, ImU32 col, float scale) {
            xs.push_back(static_cast<float>(x)); ys.push_back(static_cast<float>(y)); zs.push_back(static_cast<float>(z));
            colors.push_back(col); sizes.push_back(base * scale);
        });
        if (opts.fit && !xs.empty()) {
            auto fit = [](const std::vector<float>& values) {
                const auto ends = std::minmax_element(values.begin(), values.end());
                const double lo = *ends.first, hi = *ends.second;
                const double pad = hi > lo ? (hi - lo) * 0.02 : 0.5;
                return std::pair<double, double>{lo - pad, hi + pad};
            };
            const auto x = fit(xs), y = fit(ys), z = fit(zs);
            ImPlot3D::SetupAxesLimits(x.first, x.second, y.first, y.second, z.first, z.second, ImPlot3DCond_Always);
        }
        auto& press = plot3d_store->presses[box->ID];
        auto rotation = [&] { return std::array<double, 4>{box->Rotation.x, box->Rotation.y, box->Rotation.z, box->Rotation.w}; };
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right) && ImGui::IsWindowHovered() &&
            ImGui::IsMouseHoveringRect(pos, ImVec2(pos.x + size.x, pos.y + size.y))) {
            press.down = true;
            press.restorable = !ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Right);
            press.max_d2 = 0;
            press.start = press.last = rotation();
        }
        if (press.down) {
            if (press.last != rotation() || box->AnimationTime > 0) press.restorable = false;
            if (ImGui::IsMousePosValid()) {
                const auto& io = ImGui::GetIO();
                const float dx = io.MousePos.x - io.MouseClickedPos[ImGuiMouseButton_Right].x;
                const float dy = io.MousePos.y - io.MouseClickedPos[ImGuiMouseButton_Right].y;
                press.max_d2 = std::max(press.max_d2, dx * dx + dy * dy);
            }
            if (ImGui::IsMouseReleased(ImGuiMouseButton_Right)) {
                if (press.restorable && caliper_live_views::camera_press_is_click(press.max_d2))
                    box->Rotation = ImPlot3DQuat(press.start[0], press.start[1], press.start[2], press.start[3]);
                press.down = false;
            }
        }
        ImPlot3DSpec spec;
        spec.Marker = ImPlot3DMarker_Square;
        spec.MarkerSize = base;
        spec.FillAlpha = 1.0f;
        spec.LineWeight = 0;
        spec.MarkerFillColors = spec.MarkerLineColors = colors.data();
        spec.MarkerSizes = sizes.data();
        ImPlot3D::PlotScatter("##points", xs.data(), ys.data(), zs.data(), static_cast<int>(xs.size()), spec);
        ImPlot3D::EndPlot();
        if (press.down && box->AnimationTime > 0) press.restorable = false;
        press.last = rotation();
        plots3d.push_back({id, {pos.x, pos.y, size.x, size.y}, rotation()});
    }
    ImPlot3D::PopStyleVar();
    ImGui::PopFont();
    ImPlot3D::PopStyleColor(6);
    ImPlot3D::SetCurrentContext(previous);
    record_last_item("plot3d", id);
}

void ImGuiUiBackend::plot_bars(
    std::string_view label,
    const double* xs,
    const double* ys,
    std::size_t count,
    const UiPlotSpec& style) {
    if (!plot_style_active_ || count == 0 || !xs || !ys)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    const std::string label_str(label);
    ImPlotSpec im = make_implot_style(style);
    if (!style.fill_color.has_value() && style.color.has_value())
        im.FillColor = ImGui::ColorConvertU32ToFloat4(static_cast<ImU32>(*style.color));
    if (style.horizontal)
        im.Flags |= ImPlotBarsFlags_Horizontal;
    ImPlot::PlotBars(label_str.c_str(), xs, ys, static_cast<int>(count), style.bar_size, im);

    if (style.key_space.empty())
        return;

    auto key_for = [&](std::size_t idx) -> UiPickKey {
        if (idx < style.keys.size())
            return style.keys[idx];
        if (style.key.has_value())
            return *style.key;
        return UiPickKey::from_int(static_cast<std::int64_t>(idx));
    };

    const double half_w = 0.5 * style.bar_size;
    auto bar_screen_rect = [&](std::size_t i, ImVec2* rmin, ImVec2* rmax) -> bool {
        if (!std::isfinite(xs[i]) || !std::isfinite(ys[i]))
            return false;
        double x0 = 0.0;
        double x1 = 0.0;
        double y0 = 0.0;
        double y1 = 0.0;
        if (style.horizontal) {
            x0 = std::min(0.0, xs[i]);
            x1 = std::max(0.0, xs[i]);
            y0 = ys[i] - half_w;
            y1 = ys[i] + half_w;
        } else {
            x0 = xs[i] - half_w;
            x1 = xs[i] + half_w;
            y0 = std::min(0.0, ys[i]);
            y1 = std::max(0.0, ys[i]);
        }
        const ImVec2 p0 = ImPlot::PlotToPixels(x0, y0);
        const ImVec2 p1 = ImPlot::PlotToPixels(x1, y1);
        if (!std::isfinite(p0.x) || !std::isfinite(p0.y) || !std::isfinite(p1.x) || !std::isfinite(p1.y))
            return false;
        *rmin = ImVec2(std::min(p0.x, p1.x), std::min(p0.y, p1.y));
        *rmax = ImVec2(std::max(p0.x, p1.x), std::max(p0.y, p1.y));
        return true;
    };

    std::optional<std::size_t> just_hovered_idx;
    std::optional<std::size_t> just_clicked_idx;
    if (plot_is_hovered_zero_lag() && !plot_tool_active_) {
        const ImGuiIO& io = ImGui::GetIO();
        std::optional<std::size_t> hit_i;
        for (std::size_t i = 0; i < count; ++i) {
            ImVec2 rmin;
            ImVec2 rmax;
            if (!bar_screen_rect(i, &rmin, &rmax))
                continue;
            if (io.MousePos.x >= rmin.x - 1.0f && io.MousePos.x <= rmax.x + 1.0f &&
                io.MousePos.y >= rmin.y - 1.0f && io.MousePos.y <= rmax.y + 1.0f) {
                hit_i = i;
            }
        }
        if (hit_i.has_value()) {
            const std::size_t bi = *hit_i;
            UiPickData pk;
            pk.key = key_for(bi);
            pk.space = style.key_space;
            pk.panel = panel_id_;
            pk.entity = label_str;
            pk.index = static_cast<std::int64_t>(bi);
            pk.row = static_cast<std::int64_t>(bi);
            pk.x = xs[bi];
            pk.y = ys[bi];
            last_mark_pick_.hover_pick = pk;
            just_hovered_idx = bi;

            const bool clicked = style.selectable &&
                ImGui::IsMouseReleased(ImGuiMouseButton_Left) &&
                !ImGui::IsMouseDragging(ImGuiMouseButton_Left) &&
                !imgui_mouse_dragged_before_release(io, ImGuiMouseButton_Left);
            if (clicked) {
                last_mark_pick_.click_pick = std::move(pk);
                just_clicked_idx = bi;
            }
        }
    }

    if (!style.auto_highlight)
        return;

    ImDrawList* pdl = ImPlot::GetPlotDrawList();
    if (!pdl)
        return;

    ImPlot::PushPlotClipRect();
    for (std::size_t idx = 0; idx < count; ++idx) {
        ImVec2 rmin;
        ImVec2 rmax;
        if (!bar_screen_rect(idx, &rmin, &rmax))
            continue;
        draw_key_highlight(pdl, style.key_space, key_for(idx),
            just_hovered_idx.has_value() && *just_hovered_idx == idx,
            just_clicked_idx.has_value() && *just_clicked_idx == idx,
            [&](bool is_hov, bool is_sel) {
                ImU32 ring = 0;
                ImU32 halo = 0;
                mark_highlight_colors(is_hov, is_sel, &ring, &halo);
                const float pad = is_sel ? 2.5f : 1.5f;
                pdl->AddRect(
                    ImVec2(rmin.x - pad, rmin.y - pad),
                    ImVec2(rmax.x + pad, rmax.y + pad),
                    halo,
                    0.0f,
                    ImDrawFlags_None,
                    is_sel ? 6.0f : 4.0f);
                pdl->AddRect(rmin, rmax, ring, 0.0f, ImDrawFlags_None, is_sel ? 2.6f : 1.8f);
                if (is_sel) {
                    pdl->AddRect(
                        ImVec2(rmin.x - 3.5f, rmin.y - 3.5f),
                        ImVec2(rmax.x + 3.5f, rmax.y + 3.5f),
                        sternbild::with_alpha(sternbild::col::parchment, 210),
                        0.0f,
                        ImDrawFlags_None,
                        1.2f);
                }
            });
    }
    ImPlot::PopPlotClipRect();
}

void ImGuiUiBackend::plot_shaded(
    std::string_view label,
    const double* xs,
    const double* ys1,
    const double* ys2,
    double yref,
    std::size_t count,
    const UiPlotSpec& style) {
    if (!plot_style_active_ || count == 0 || !xs || !ys1)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    const std::string label_str(label);
    ImPlotSpec im = make_implot_style(style);
    if (!style.fill_color.has_value() && style.color.has_value())
        im.FillColor = ImGui::ColorConvertU32ToFloat4(static_cast<ImU32>(*style.color));
    if (!style.fill_alpha.has_value())
        im.FillAlpha = 0.25f;
    if (ys2 != nullptr) {
        ImPlot::PlotShaded(label_str.c_str(), xs, ys1, ys2, static_cast<int>(count), im);
    } else {
        ImPlot::PlotShaded(label_str.c_str(), xs, ys1, static_cast<int>(count), yref, im);
    }
}

void ImGuiUiBackend::plot_inf_lines(
    std::string_view label,
    const double* coords,
    std::size_t count,
    bool horizontal,
    const UiPlotSpec& style) {
    if (!plot_style_active_ || count == 0 || !coords)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    const std::string label_str(label);
    ImPlotSpec im = make_implot_style(style);
    if (horizontal)
        im.Flags |= ImPlotInfLinesFlags_Horizontal;
    ImPlot::PlotInfLines(label_str.c_str(), coords, static_cast<int>(count), im);
}

namespace {

ImPlotDragToolFlags make_drag_tool_flags(const UiPlotDragOptions& opts) {
    ImPlotDragToolFlags flags = ImPlotDragToolFlags_None;
    if (opts.no_fit)
        flags |= ImPlotDragToolFlags_NoFit;
    if (opts.no_inputs)
        flags |= ImPlotDragToolFlags_NoInputs;
    if (opts.delayed)
        flags |= ImPlotDragToolFlags_Delayed;
    return flags;
}

ImVec4 resolve_drag_tool_color(const UiLookColors& look, const UiPlotDragOptions& opts) {
    const ImU32 col = opts.color.has_value()
        ? static_cast<ImU32>(*opts.color)
        : (look.accent ? look.accent : sternbild::col::bronze);
    return ImGui::ColorConvertU32ToFloat4(col);
}

}  // namespace

void ImGuiUiBackend::plot_heatmap(
    std::string_view label,
    const double* values,
    int rows,
    int cols,
    const UiHeatmapOptions& opts) {
    if (!plot_style_active_ || !values || rows <= 0 || cols <= 0)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();

    const std::string cmap_name = opts.colormap.empty() ? std::string("viridis") : opts.colormap;
    const std::uint32_t* lut = lookup_ui_colormap_lut(cmap_name);
    if (!lut)
        lut = lookup_ui_colormap_lut("viridis");

    ImPlotColormap cmap_idx = -1;
    if (lut) {
        const std::string reg_name = "__caliper_" + cmap_name;
        cmap_idx = ImPlot::GetColormapIndex(reg_name.c_str());
        if (cmap_idx == -1) {
            cmap_idx = ImPlot::AddColormap(
                reg_name.c_str(),
                reinterpret_cast<const ImU32*>(lut),
                256,
                /*qual=*/true);
        }
    }

    const bool pushed_cmap = (cmap_idx != -1);
    if (pushed_cmap)
        ImPlot::PushColormap(cmap_idx);

    const std::string label_str(label);
    const char* fmt_ptr = opts.label_format.empty() ? nullptr : opts.label_format.c_str();
    const double xmin = opts.x_min.value_or(0.0);
    const double xmax = opts.x_max.value_or(static_cast<double>(cols));
    const double ymin = opts.y_min.value_or(0.0);
    const double ymax = opts.y_max.value_or(static_cast<double>(rows));

    ImPlotSpec spec;
    if (opts.col_major)
        spec.Flags |= ImPlotHeatmapFlags_ColMajor;

    ImPlot::PlotHeatmap(
        label_str.c_str(),
        values,
        rows,
        cols,
        opts.scale_min,
        opts.scale_max,
        fmt_ptr,
        ImPlotPoint(xmin, ymin),
        ImPlotPoint(xmax, ymax),
        spec);

    if (pushed_cmap)
        ImPlot::PopColormap();
}

UiSourceMarkPick ImGuiUiBackend::plot_heatmap_source(
    std::string_view label,
    const UiSourceImageRequest& req,
    const UiHeatmapOptions& opts) {
    UiSourceMarkPick pick;
    if (!plot_style_active_)
        return pick;

    const std::string label_str(label);
    const std::string widget_key = "hm:" + active_plot_title_ + ":" + label_str;

    ImTextureRef tex_ref;
    int img_w = 0;
    int img_h = 0;
    if (!resolve_source_texture_ref(widget_key, req, &tex_ref, &img_w, &img_h))
        return pick;

    const double xmin = opts.x_min.value_or(0.0);
    const double xmax = opts.x_max.value_or(static_cast<double>(img_w));
    const double ymin = opts.y_min.value_or(0.0);
    const double ymax = opts.y_max.value_or(static_cast<double>(img_h));

    const ImVec2 plot_sz = ImPlot::GetPlotSize();
    const ImPlotRect lim = ImPlot::GetPlotLimits();
    const double full_x = std::max(1e-9, std::fabs(xmax - xmin));
    const double full_y = std::max(1e-9, std::fabs(ymax - ymin));
    const double lim_x = std::fabs(lim.X.Max - lim.X.Min);
    const double lim_y = std::fabs(lim.Y.Max - lim.Y.Min);
    const double vis_x = (std::isfinite(lim_x) && lim_x > 1e-9)
        ? lim_x
        : std::max(1e-9, plot_explicit_x_span_.value_or(full_x));
    const double vis_y = (std::isfinite(lim_y) && lim_y > 1e-9)
        ? lim_y
        : std::max(1e-9, plot_explicit_y_span_.value_or(full_y));
    const double vis_tex_x = static_cast<double>(img_w) * (vis_x / full_x);
    const double vis_tex_y = static_cast<double>(img_h) * (vis_y / full_y);
    const float fb_scale =
        ImGui::GetIO().DisplayFramebufferScale.x > 0.0f ? ImGui::GetIO().DisplayFramebufferScale.x : 1.0f;
    const bool magnify =
        plot_sz.x > 0.0f && plot_sz.y > 0.0f &&
        std::min(static_cast<double>(plot_sz.x) / std::max(1e-6, vis_tex_x),
                 static_cast<double>(plot_sz.y) / std::max(1e-6, vis_tex_y)) *
                static_cast<double>(fb_scale) >=
            1.0;

    ImDrawList* pdl = ImPlot::GetPlotDrawList();
    const ImGuiPlatformIO& pio = ImGui::GetPlatformIO();
    if (magnify && pdl && pio.DrawCallback_SetSamplerNearest)
        pdl->AddCallback(pio.DrawCallback_SetSamplerNearest, nullptr);
    ImPlot::PlotImage(
        label_str.c_str(),
        tex_ref,
        ImPlotPoint(xmin, ymin),
        ImPlotPoint(xmax, ymax));
    if (magnify && pdl && pio.DrawCallback_SetSamplerLinear)
        pdl->AddCallback(pio.DrawCallback_SetSamplerLinear, nullptr);

    if (img_w > 0 && img_h > 0 && plot_is_hovered_zero_lag()) {
        const double dx = xmax - xmin;
        const double dy = ymax - ymin;
        if (std::fabs(dx) > 1e-12 && std::fabs(dy) > 1e-12) {
            const ImPlotPoint mp = ImPlot::GetPlotMousePos();
            // ImPlot::PlotImage maps (xmin, ymax) -> uv(0, 0) and (xmax, ymin) -> uv(1, 1).
            const double u = (mp.x - xmin) / dx;
            const double v = (ymax - mp.y) / dy;
            if (std::isfinite(u) && std::isfinite(v) &&
                u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0) {
                const int tx = std::clamp(static_cast<int>(std::floor(u * static_cast<double>(img_w))), 0, img_w - 1);
                const int ty = std::clamp(static_cast<int>(std::floor(v * static_cast<double>(img_h))), 0, img_h - 1);
                UiPickData pk = build_source_texel_pick(req, label_str, img_w, img_h, /*channels=*/1, tx, ty);
                pick.hover_pick = pk;

                const ImGuiIO& io = ImGui::GetIO();
                const bool clicked = req.selectable && !plot_tool_active_ &&
                    ImGui::IsMouseReleased(ImGuiMouseButton_Left) &&
                    !ImGui::IsMouseDragging(ImGuiMouseButton_Left) &&
                    !imgui_mouse_dragged_before_release(io, ImGuiMouseButton_Left);
                if (clicked)
                    pick.click_pick = std::move(pk);
            }
        }
    }

    const std::string resolved_space = !req.key_space.empty() ? req.key_space : req.source.source_id;
    if (req.auto_highlight && !resolved_space.empty() && img_w > 0 && img_h > 0 && pdl) {
        const ImVec2 p0 = ImPlot::PlotToPixels(xmin, ymax);
        const ImVec2 p1 = ImPlot::PlotToPixels(xmax, ymin);
        const ImVec2 rmin(std::min(p0.x, p1.x), std::min(p0.y, p1.y));
        const ImVec2 rmax(std::max(p0.x, p1.x), std::max(p0.y, p1.y));
        draw_image_rect_highlights(
            pdl, plot_clip_min_, plot_clip_max_, rmin, rmax,
            resolved_space, req.key, img_w, img_h, true,
            pick.hover_pick, pick.click_pick);
    }
    return pick;
}

bool ImGuiUiBackend::plot_hovered() {
    if (!plot_style_active_) return false;
    if (!plot_no_inputs_) return ImPlot::IsPlotHovered();
    // ImPlot skips its hover update when its normal input is disabled for a custom gesture.
    const ImVec2 pos = ImPlot::GetPlotPos(), size = ImPlot::GetPlotSize();
    return ImGui::IsWindowHovered() && ImGui::IsMouseHoveringRect(pos, ImVec2(pos.x + size.x, pos.y + size.y));
}

std::pair<double, double> ImGuiUiBackend::plot_mouse_pos() {
    if (!plot_style_active_)
        return {0.0, 0.0};
    const ImPlotPoint p = ImPlot::GetPlotMousePos();
    return {p.x, p.y};
}

std::tuple<bool, double, double> ImGuiUiBackend::plot_clicked(int mouse_button) {
    if (!plot_style_active_ || !ImPlot::IsPlotHovered() || plot_tool_active_)
        return {false, 0.0, 0.0};
    const ImGuiIO& io = ImGui::GetIO();
    if (!ImGui::IsMouseReleased(mouse_button) ||
        ImGui::IsMouseDragging(mouse_button) ||
        imgui_mouse_dragged_before_release(io, mouse_button)) {
        return {false, 0.0, 0.0};
    }
    const ImPlotPoint p = ImPlot::GetPlotMousePos();
    return {true, p.x, p.y};
}

std::tuple<bool, double, double> ImGuiUiBackend::plot_double_clicked(int mouse_button) {
    if (!plot_style_active_ || !ImPlot::IsPlotHovered() || plot_tool_active_)
        return {false, 0.0, 0.0};
    if (!ImGui::IsMouseDoubleClicked(mouse_button))
        return {false, 0.0, 0.0};
    const ImPlotPoint p = ImPlot::GetPlotMousePos();
    return {true, p.x, p.y};
}

std::pair<double, bool> ImGuiUiBackend::plot_drag_line_x(
    int id,
    double x,
    const UiPlotDragOptions& opts) {
    if (!plot_style_active_)
        return {x, false};
    if (vector_surface_.active())
        vector_surface_.flush();
    double val = x;
    bool clicked = false;
    bool hovered = false;
    bool held = false;
    const bool changed = ImPlot::DragLineX(
        id,
        &val,
        resolve_drag_tool_color(look_, opts),
        opts.thickness,
        make_drag_tool_flags(opts),
        &clicked,
        &hovered,
        &held);
    if (changed || clicked || hovered || held)
        plot_tool_active_ = true;
    return {val, changed};
}

std::pair<double, bool> ImGuiUiBackend::plot_drag_line_y(
    int id,
    double y,
    const UiPlotDragOptions& opts) {
    if (!plot_style_active_)
        return {y, false};
    if (vector_surface_.active())
        vector_surface_.flush();
    double val = y;
    bool clicked = false;
    bool hovered = false;
    bool held = false;
    const bool changed = ImPlot::DragLineY(
        id,
        &val,
        resolve_drag_tool_color(look_, opts),
        opts.thickness,
        make_drag_tool_flags(opts),
        &clicked,
        &hovered,
        &held);
    if (changed || clicked || hovered || held)
        plot_tool_active_ = true;
    return {val, changed};
}

std::tuple<double, double, bool> ImGuiUiBackend::plot_drag_point(
    int id,
    double x,
    double y,
    const UiPlotDragOptions& opts) {
    if (!plot_style_active_)
        return {x, y, false};
    if (vector_surface_.active())
        vector_surface_.flush();
    double vx = x;
    double vy = y;
    bool clicked = false;
    bool hovered = false;
    bool held = false;
    const bool changed = ImPlot::DragPoint(
        id,
        &vx,
        &vy,
        resolve_drag_tool_color(look_, opts),
        opts.size,
        make_drag_tool_flags(opts),
        &clicked,
        &hovered,
        &held);
    if (changed || clicked || hovered || held)
        plot_tool_active_ = true;
    return {vx, vy, changed};
}

std::tuple<double, double, double, double, bool> ImGuiUiBackend::plot_drag_rect(
    int id,
    double x1,
    double y1,
    double x2,
    double y2,
    const UiPlotDragOptions& opts) {
    if (!plot_style_active_)
        return {x1, y1, x2, y2, false};
    if (vector_surface_.active())
        vector_surface_.flush();
    double rx1 = x1;
    double ry1 = y1;
    double rx2 = x2;
    double ry2 = y2;
    bool clicked = false;
    bool hovered = false;
    bool held = false;
    const bool changed = ImPlot::DragRect(
        id,
        &rx1,
        &ry1,
        &rx2,
        &ry2,
        resolve_drag_tool_color(look_, opts),
        make_drag_tool_flags(opts),
        &clicked,
        &hovered,
        &held);
    if (changed || clicked || hovered || held)
        plot_tool_active_ = true;
    return {rx1, ry1, rx2, ry2, changed};
}

std::pair<float, float> ImGuiUiBackend::plot_to_pixels(double x, double y) {
    if (!plot_style_active_)
        return {0.0f, 0.0f};
    const ImVec2 px = ImPlot::PlotToPixels(x, y);
    return {px.x, px.y};
}

std::pair<float, float> ImGuiUiBackend::plot_to_local_pixels(double x, double y) {
    if (!plot_style_active_)
        return {0.0f, 0.0f};
    const ImVec2 px = ImPlot::PlotToPixels(x, y);
    return {px.x - plot_rect_min_.x, px.y - plot_rect_min_.y};
}

std::pair<double, double> ImGuiUiBackend::pixels_to_plot(float px, float py) {
    if (!plot_style_active_)
        return {0.0, 0.0};
    const ImPlotPoint pt = ImPlot::PixelsToPlot(px, py);
    return {pt.x, pt.y};
}

std::pair<double, double> ImGuiUiBackend::local_pixels_to_plot(float lx, float ly) {
    if (!plot_style_active_)
        return {0.0, 0.0};
    const ImPlotPoint pt = ImPlot::PixelsToPlot(plot_rect_min_.x + lx, plot_rect_min_.y + ly);
    return {pt.x, pt.y};
}

void ImGuiUiBackend::set_next_plot_suppress_pan(bool suppress) {
    next_plot_suppress_pan_ = suppress;
}

void ImGuiUiBackend::set_next_plot_capture_active(bool active) {
    next_plot_capture_active_ = active;
}

void ImGuiUiBackend::restore_plot_input_map() {
    if (!plot_input_map_saved_)
        return;
    if (ImPlotContext* gp = ImPlot::GetCurrentContext())
        gp->InputMap = saved_plot_input_map_;
    plot_input_map_saved_ = false;
}

UiPlotLimits ImGuiUiBackend::plot_limits() {
    if (!plot_style_active_)
        return UiPlotLimits{};
    const ImPlotRect r = ImPlot::GetPlotLimits();
    return UiPlotLimits{r.X.Min, r.X.Max, r.Y.Min, r.Y.Max};
}

void ImGuiUiBackend::plot_draw_line(
    float x1,
    float y1,
    float x2,
    float y2,
    std::uint32_t color,
    float thickness) {
    if (!plot_style_active_ || thickness <= 0.0f)
        return;
    ImDrawList* dl = ImPlot::GetPlotDrawList();
    if (!dl)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    ImPlot::PushPlotClipRect();
    dl->AddLine(ImVec2(x1, y1), ImVec2(x2, y2), static_cast<ImU32>(color), thickness);
    ImPlot::PopPlotClipRect();
}

void ImGuiUiBackend::plot_draw_rect(
    float x,
    float y,
    float w,
    float h,
    std::uint32_t color,
    float thickness) {
    if (!plot_style_active_ || thickness <= 0.0f)
        return;
    const ImVec2 p_min(std::min(x, x + w), std::min(y, y + h));
    const ImVec2 p_max(std::max(x, x + w), std::max(y, y + h));
    if (p_max.x <= p_min.x || p_max.y <= p_min.y)
        return;
    ImDrawList* dl = ImPlot::GetPlotDrawList();
    if (!dl)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    ImPlot::PushPlotClipRect();
    dl->AddRect(p_min, p_max, static_cast<ImU32>(color), 0.0f, thickness, ImDrawFlags_None);
    ImPlot::PopPlotClipRect();
}

void ImGuiUiBackend::plot_draw_rect_filled(
    float x,
    float y,
    float w,
    float h,
    std::uint32_t color) {
    if (!plot_style_active_)
        return;
    const ImVec2 p_min(std::min(x, x + w), std::min(y, y + h));
    const ImVec2 p_max(std::max(x, x + w), std::max(y, y + h));
    if (p_max.x <= p_min.x || p_max.y <= p_min.y)
        return;
    ImDrawList* dl = ImPlot::GetPlotDrawList();
    if (!dl)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    ImPlot::PushPlotClipRect();
    dl->AddRectFilled(p_min, p_max, static_cast<ImU32>(color), 0.0f, ImDrawFlags_None);
    ImPlot::PopPlotClipRect();
}

void ImGuiUiBackend::plot_draw_circle(
    float cx,
    float cy,
    float r,
    std::uint32_t color,
    float thickness) {
    if (!plot_style_active_ || r <= 0.0f || thickness <= 0.0f)
        return;
    ImDrawList* dl = ImPlot::GetPlotDrawList();
    if (!dl)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    ImPlot::PushPlotClipRect();
    dl->AddCircle(ImVec2(cx, cy), r, static_cast<ImU32>(color), 0, thickness);
    ImPlot::PopPlotClipRect();
}

void ImGuiUiBackend::plot_draw_circle_filled(
    float cx,
    float cy,
    float r,
    std::uint32_t color) {
    if (!plot_style_active_ || r <= 0.0f)
        return;
    ImDrawList* dl = ImPlot::GetPlotDrawList();
    if (!dl)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    ImPlot::PushPlotClipRect();
    dl->AddCircleFilled(ImVec2(cx, cy), r, static_cast<ImU32>(color), 0);
    ImPlot::PopPlotClipRect();
}

void ImGuiUiBackend::plot_draw_text(
    float x,
    float y,
    std::string_view text,
    std::uint32_t color,
    bool mono) {
    if (!plot_style_active_ || text.empty())
        return;
    ImDrawList* dl = ImPlot::GetPlotDrawList();
    if (!dl)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    ImFont* raw_font = mono ? look_.mono_font : look_.ui_font;
    ImFont* font = raw_font ? raw_font : ImGui::GetFont();
    const float raw_size = mono ? look_.mono_size : look_.ui_size;
    const float font_size = raw_size > 0.0f ? raw_size : ImGui::GetFontSize();

    ImPlot::PushPlotClipRect();
    const ImVec2 cmin = dl->GetClipRectMin();
    const ImVec2 cmax = dl->GetClipRectMax();
    dl->AddText(
        font,
        font_size,
        ImVec2(x, y),
        static_cast<ImU32>(color),
        text.data(),
        text.data() + text.size());
    if ((color >> 24) != 0u && font) {
        const ImVec2 sz = font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, text.data(), text.data() + text.size());
        record_text_item(text, x, y, x + sz.x, y + sz.y, cmin, cmax, plot_region_id_, true, true);
    }
    ImPlot::PopPlotClipRect();
}

void ImGuiUiBackend::plot_finish() {
    if (!plot_style_active_)
        return;
    if (active_surface_kind_ == ActiveSurfaceKind::Plot && vector_surface_.active()) {
        canvas_saved_hit_ = vector_surface_.finish();
        active_surface_kind_ = ActiveSurfaceKind::None;
        restore_window_clip_rect();
    }
    if (ImPlotContext* gp = ImPlot::GetCurrentContext(); gp && gp->CurrentPlot) {
        if (plot_overlay_hook_ && *plot_overlay_hook_)
            (*plot_overlay_hook_)();
        const ImVec2 plot_pos = ImPlot::GetPlotPos();
        const ImVec2 plot_size = ImPlot::GetPlotSize();
        ImPlotPlot& plot = *gp->CurrentPlot;
        ImPlot::EndPlot();

        if (plot_appearance_history_ && plot.Items.GetItemCount() > 0) {
            auto& saved = (*plot_appearance_history_)[{plot_body_id_, plot.ID}];
            saved.colormap_index = plot.Items.ColormapIdx;
            saved.marker_index = plot.Items.MarkerIdx;
            saved.items.resize(plot.Items.GetItemCount());
            for (int i = 0; i < plot.Items.GetItemCount(); ++i) {
                const ImPlotItem& item = *plot.Items.GetItemByIndex(i);
                saved.items[i] = {item.ID, item.Color, item.Marker, item.Show};
            }
        }

        const ImVec2 rmin = ImGui::GetItemRectMin();
        const ImVec2 rmax = ImGui::GetItemRectMax();
        if (rmax.x > rmin.x && rmax.y > rmin.y) {
            record_rect_item("plot", active_plot_title_, rmin, rmax);
        } else {
            record_rect_item(
                "plot",
                active_plot_title_,
                plot_pos,
                ImVec2(plot_pos.x + plot_size.x, plot_pos.y + plot_size.y));
        }
    }

    pop_plot_style(plot_pushed_font_, plot_pushed_colormap_, plot_pushed_colors_, plot_pushed_vars_);
    restore_plot_input_map();
    plot_style_active_ = false;
    plot_tool_active_ = false;
    plot_pan_suppressed_ = false;
    plot_capture_active_ = false;
    plot_has_pre_pan_limits_ = false;
    active_plot_title_.clear();
}

// ---- Clipped 2-D canvas & 2-D vector surface -------------------------------

namespace {

FillOptions to_vector_fill_opts(const UiCanvasFillOptions& opts) {
    FillOptions out;
    out.rule = (opts.rule == UiCanvasFillRule::EvenOdd) ? FillRule::EvenOdd : FillRule::NonZero;
    out.id = opts.id;
    out.hit_padding = opts.hit_padding;
    out.test_hit = opts.key.has_value();
    return out;
}

StrokeOptions to_vector_stroke_opts(const UiCanvasStrokeOptions& opts) {
    StrokeOptions out;
    switch (opts.join) {
        case UiCanvasLineJoin::Round: out.join = LineJoin::Round; break;
        case UiCanvasLineJoin::Bevel: out.join = LineJoin::Bevel; break;
        case UiCanvasLineJoin::Miter:
        default: out.join = LineJoin::Miter; break;
    }
    switch (opts.cap) {
        case UiCanvasLineCap::Round: out.cap = LineCap::Round; break;
        case UiCanvasLineCap::Square: out.cap = LineCap::Square; break;
        case UiCanvasLineCap::Butt:
        default: out.cap = LineCap::Butt; break;
    }
    out.miter_limit = opts.miter_limit;
    out.screen_space_width = opts.screen_space;
    out.id = opts.id;
    out.hit_padding = opts.hit_padding;
    out.test_hit = opts.key.has_value();
    return out;
}

}  // namespace

UiCanvasInput ImGuiUiBackend::capture_plot_canvas_input(ImVec2 rmin, ImVec2 rmax) const {
    const ImPlotContext* gp = ImPlot::GetCurrentContext();
    const ImPlotPlot* cur_plot = gp ? gp->CurrentPlot : nullptr;
    const ImGuiID plot_id = cur_plot ? cur_plot->ID : 0;
    const ImGuiContext* g = ImGui::GetCurrentContext();
    // ImPlot submits its plot rect with ImGuiButtonFlags_AllowOverlap, which defers
    // plot.Hovered by one frame on pointer entry even after ItemHoverable passes all
    // window/rect/occlusion checks and sets g->HoveredId = plot_id. Accepting
    // g->HoveredId == plot_id gives canvas.* inside plot.begin zero-frame hover latency
    // matching canvas.begin and scene.begin.
    const bool hovered = ImPlot::IsPlotHovered() || (plot_id != 0 && g && g->HoveredId == plot_id);
    const bool active = (plot_id != 0 && g && g->ActiveId == plot_id) || (cur_plot && cur_plot->Held);
    const bool activated =
        (plot_id != 0 && g && g->ActiveId == plot_id && g->ActiveIdPreviousFrame != plot_id);
    const bool deactivated =
        (plot_id != 0 && g && g->ActiveId != plot_id && g->ActiveIdPreviousFrame == plot_id);
    const bool owns_wheel = hovered || active;
    return capture_canvas_input_from_flags(
        rmin, rmax, hovered, active, activated, deactivated, owns_wheel, owns_wheel);
}

ImDrawList* ImGuiUiBackend::active_surface_draw_list() const {
    switch (active_surface_kind_) {
        case ActiveSurfaceKind::Canvas:
            return acquire_canvas_draw_list(has_canvas_, canvas_clip_min_, canvas_clip_max_);
        case ActiveSurfaceKind::Plot:
            if (!plot_style_active_ || plot_clip_max_.x <= plot_clip_min_.x ||
                plot_clip_max_.y <= plot_clip_min_.y) {
                return nullptr;
            }
            return ImPlot::GetPlotDrawList();
        case ActiveSurfaceKind::Scene:
            if (!scene_open_ || !scene_draw_list_ ||
                scene_clip_max_.x <= scene_clip_min_.x || scene_clip_max_.y <= scene_clip_min_.y) {
                return nullptr;
            }
            return scene_draw_list_;
        case ActiveSurfaceKind::None:
        default:
            return nullptr;
    }
}

ImVec2 ImGuiUiBackend::active_surface_clip_min() const {
    switch (active_surface_kind_) {
        case ActiveSurfaceKind::Plot: return plot_clip_min_;
        case ActiveSurfaceKind::Scene: return scene_clip_min_;
        case ActiveSurfaceKind::Canvas:
        case ActiveSurfaceKind::None:
        default:
            return canvas_clip_min_;
    }
}

ImVec2 ImGuiUiBackend::active_surface_clip_max() const {
    switch (active_surface_kind_) {
        case ActiveSurfaceKind::Plot: return plot_clip_max_;
        case ActiveSurfaceKind::Scene: return scene_clip_max_;
        case ActiveSurfaceKind::Canvas:
        case ActiveSurfaceKind::None:
        default:
            return canvas_clip_max_;
    }
}

int ImGuiUiBackend::active_surface_region_id() const {
    switch (active_surface_kind_) {
        case ActiveSurfaceKind::Plot: return plot_region_id_;
        case ActiveSurfaceKind::Scene: return scene_region_id_;
        case ActiveSurfaceKind::Canvas:
        case ActiveSurfaceKind::None:
        default:
            return canvas_region_id_;
    }
}

void ImGuiUiBackend::finish_open_canvas_for_imgui() {
    if (active_surface_kind_ == ActiveSurfaceKind::Canvas && vector_surface_.active()) {
        canvas_saved_hit_ = vector_surface_.finish();
        restore_window_clip_rect();
        canvas_vector_finished_ = true;
        active_surface_kind_ = ActiveSurfaceKind::None;
    }
}

bool ImGuiUiBackend::require_active_vector_surface(std::string* error_out) const {
    if (vector_surface_.active())
        return true;
    if (canvas_vector_finished_) {
        if (error_out) {
            *error_out =
                "canvas surface was closed by an intervening UI call; call canvas.begin or canvas.reserve again";
        }
        return false;
    }
    if (error_out)
        *error_out = "canvas.begin or canvas.reserve must be called before drawing on canvas (or call inside plot.begin / scene.begin)";
    return false;
}

bool ImGuiUiBackend::use_legacy_canvas_path(bool has_opts) const {
    if (active_surface_kind_ != ActiveSurfaceKind::Canvas)
        return false;
    if (!canvas_legacy_mode_ || has_opts)
        return false;
    if (!vector_surface_.active())
        return !canvas_vector_finished_;
    if (vector_surface_.transform_depth() != 0)
        return false;
    const Affine2D& m = vector_surface_.current_transform();
    return m.a == 1.0f && m.b == 0.0f && m.c == 0.0f && m.d == 1.0f &&
           m.tx == 0.0f && m.ty == 0.0f;
}

TextOptions ImGuiUiBackend::resolve_vector_text_options(const UiCanvasTextOptions& opts) const {
    TextOptions out;
    ImFont* raw_font = opts.mono ? look_.mono_font : look_.ui_font;
    out.font = raw_font ? raw_font : (ImGui::GetCurrentContext() ? ImGui::GetFont() : nullptr);
    if (opts.size > 0.0f && std::isfinite(opts.size)) {
        out.font_size = opts.size;
    } else {
        const float raw_size = opts.mono ? look_.mono_size : look_.ui_size;
        out.font_size = raw_size > 0.0f
            ? raw_size
            : (ImGui::GetCurrentContext() ? ImGui::GetFontSize() : 13.0f);
    }
    out.align_x = opts.align_x;
    out.align_y = opts.align_y;
    out.id = opts.id;
    out.test_hit = opts.key.has_value();
    return out;
}

void ImGuiUiBackend::record_canvas_mark_hit_and_highlight(
    const std::optional<UiPickKey>& key,
    std::string_view key_space,
    bool auto_highlight,
    bool selectable,
    bool hit) {
    if (!key.has_value())
        return;
    const std::string sp = key_space.empty() ? std::string("default") : std::string(key_space);
    const bool just_hovered = hit && (last_canvas_input_.hovered || last_canvas_input_.active);
    const bool just_clicked = hit && last_canvas_input_.clicked.left && selectable;
    if (just_hovered || just_clicked) {
        UiPickData pk;
        pk.key = *key;
        pk.space = sp;
        pk.panel = panel_id_;
        if (auto iv = key->as_int()) {
            pk.index = *iv;
            pk.row = *iv;
        }
        pk.x = static_cast<double>(last_canvas_input_.x);
        pk.y = static_cast<double>(last_canvas_input_.y);
        if (just_hovered)
            last_mark_pick_.hover_pick = pk;
        if (just_clicked)
            last_mark_pick_.click_pick = std::move(pk);
    }
    if (auto_highlight) {
        vector_surface_.flush();
        draw_key_highlight(vector_surface_.draw_list(), sp, *key, just_hovered, just_clicked,
            [&](bool is_hov, bool is_sel) {
                ImU32 ring = 0, halo = 0;
                mark_highlight_colors(is_hov, is_sel, &ring, &halo);
                vector_surface_.emit_highlight_last(ring, halo, is_sel ? 2.8f : 1.8f, is_sel ? 7.5f : 4.8f);
                if (is_sel) vector_surface_.emit_highlight_last(
                    sternbild::with_alpha(sternbild::col::parchment, 210), 0u, 1.0f, 0.0f);
            });
    }
}

VectorPointerScreen ImGuiUiBackend::make_vector_pointer(
    ImVec2 rmin,
    const UiCanvasInput& inp) const {
    const ImGuiIO& io = ImGui::GetIO();
    const bool valid_mouse = ImGui::IsMousePosValid(&io.MousePos);

    VectorPointerScreen ptr;
    ptr.hovered = inp.hovered;
    ptr.active = inp.active;
    if (valid_mouse) {
        ptr.screen_pos = io.MousePos;
        ptr.screen_delta = ImVec2(inp.dx, inp.dy);
        ptr.screen_press_origin = ImVec2(rmin.x + inp.origin_x, rmin.y + inp.origin_y);
    } else {
        ptr.screen_pos = rmin;
        ptr.screen_delta = ImVec2(0.0f, 0.0f);
        ptr.screen_press_origin = rmin;
    }
    ptr.down = inp.down.left;
    ptr.pressed = inp.pressed.left;
    ptr.released = inp.released.left;
    ptr.clicked = inp.clicked.left;
    ptr.double_clicked = inp.double_clicked.left;
    ptr.hit_enabled = valid_mouse && (inp.hovered || inp.active);
    return ptr;
}

bool ImGuiUiBackend::consume_vector_error(std::string* error_out) {
    if (!vector_surface_.has_error())
        return true;
    if (error_out)
        *error_out = vector_surface_.last_error();
    vector_surface_.clear_error();
    return false;
}

UiCanvasInput ImGuiUiBackend::canvas_begin(std::string_view id, float w, float h) {
    before_item();

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float eff_w = std::max(1.0f, w <= 0.0f ? avail.x : w);
    const float eff_h = std::max(1.0f, h <= 0.0f ? avail.y : h);
    const std::string id_str = id.empty() ? std::string("##canvas") : std::string(id);

    ImGui::InvisibleButton(
        id_str.c_str(),
        ImVec2(eff_w, eff_h),
        ImGuiButtonFlags_MouseButtonLeft |
            ImGuiButtonFlags_MouseButtonRight |
            ImGuiButtonFlags_MouseButtonMiddle);
    const ImVec2 rmin = ImGui::GetItemRectMin();
    const ImVec2 rmax = ImGui::GetItemRectMax();

    last_canvas_input_ = capture_last_item_canvas_input(rmin, rmax);

    canvas_rect_min_ = rmin;
    canvas_rect_max_ = rmax;
    canvas_clip_min_ = ImVec2(std::max(rmin.x, panel_min_.x), std::max(rmin.y, panel_min_.y));
    canvas_clip_max_ = ImVec2(std::min(rmax.x, panel_max_.x), std::min(rmax.y, panel_max_.y));
    has_canvas_ = true;
    canvas_legacy_mode_ = false;
    canvas_vector_finished_ = false;
    canvas_saved_hit_.clear();
    active_surface_kind_ = ActiveSurfaceKind::Canvas;
    canvas_region_id_ = next_region_id_++;

    ImDrawList* dl = acquire_canvas_draw_list(has_canvas_, canvas_clip_min_, canvas_clip_max_);
    const VectorPointerScreen ptr = make_vector_pointer(rmin, last_canvas_input_);
    vector_surface_.begin(dl, canvas_clip_min_, canvas_clip_max_, rmin, ptr);

    record_rect_item("canvas", id_str, rmin, rmax);
    return last_canvas_input_;
}

std::string ImGuiUiBackend::canvas_finish() {
    std::string hit;
    if (vector_surface_.active()) {
        hit = vector_surface_.finish();
        restore_window_clip_rect();
    } else if (canvas_vector_finished_) {
        hit = canvas_saved_hit_;
    }
    active_surface_kind_ = ActiveSurfaceKind::None;
    canvas_saved_hit_.clear();
    canvas_vector_finished_ = false;
    has_canvas_ = false;
    canvas_legacy_mode_ = false;
    return hit;
}

void ImGuiUiBackend::canvas_unwind() {
    const bool had_surface = vector_surface_.active();
    vector_surface_.unwind();
    if (had_surface)
        restore_window_clip_rect();
    active_surface_kind_ = ActiveSurfaceKind::None;
    canvas_saved_hit_.clear();
    canvas_vector_finished_ = false;
    has_canvas_ = false;
    canvas_legacy_mode_ = false;
}

std::string ImGuiUiBackend::canvas_hit() const {
    if (vector_surface_.active())
        return vector_surface_.live_hit_id();
    if (canvas_vector_finished_)
        return canvas_saved_hit_;
    return {};
}

UiCanvasRect ImGuiUiBackend::canvas_reserve(std::string_view id, float w, float h) {
    before_item();

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float eff_w = std::max(1.0f, w <= 0.0f ? avail.x : w);
    const float eff_h = std::max(1.0f, h <= 0.0f ? avail.y : h);
    const std::string id_str = id.empty() ? std::string("##canvas") : std::string(id);

    ImGui::InvisibleButton(
        id_str.c_str(),
        ImVec2(eff_w, eff_h),
        ImGuiButtonFlags_MouseButtonLeft |
            ImGuiButtonFlags_MouseButtonRight |
            ImGuiButtonFlags_MouseButtonMiddle);
    const ImVec2 rmin = ImGui::GetItemRectMin();
    const ImVec2 rmax = ImGui::GetItemRectMax();

    last_canvas_input_ = capture_last_item_canvas_input(rmin, rmax);

    canvas_rect_min_ = rmin;
    canvas_rect_max_ = rmax;
    canvas_clip_min_ = ImVec2(std::max(rmin.x, panel_min_.x), std::max(rmin.y, panel_min_.y));
    canvas_clip_max_ = ImVec2(std::min(rmax.x, panel_max_.x), std::min(rmax.y, panel_max_.y));
    has_canvas_ = true;
    canvas_legacy_mode_ = true;
    canvas_vector_finished_ = false;
    canvas_saved_hit_.clear();
    active_surface_kind_ = ActiveSurfaceKind::Canvas;
    canvas_region_id_ = next_region_id_++;

    ImDrawList* dl = acquire_canvas_draw_list(has_canvas_, canvas_clip_min_, canvas_clip_max_);
    const VectorPointerScreen ptr = make_vector_pointer(rmin, last_canvas_input_);
    vector_surface_.begin(dl, canvas_clip_min_, canvas_clip_max_, ImVec2(0.0f, 0.0f), ptr);

    record_rect_item("canvas", id_str, rmin, rmax);
    return UiCanvasRect{rmin.x, rmin.y, rmax.x - rmin.x, rmax.y - rmin.y};
}

UiCanvasInput ImGuiUiBackend::canvas_input() const {
    return last_canvas_input_;
}

UiCanvasLocalPointer ImGuiUiBackend::canvas_local_pointer() const {
    if (vector_surface_.active()) {
        const VectorLocalPointer vlp = vector_surface_.local_pointer();
        UiCanvasLocalPointer out;
        out.hovered = vlp.hovered;
        out.active = vlp.active;
        out.x = vlp.x;
        out.y = vlp.y;
        out.dx = vlp.dx;
        out.dy = vlp.dy;
        out.origin_x = vlp.origin_x;
        out.origin_y = vlp.origin_y;
        out.drag_x = vlp.drag_x;
        out.drag_y = vlp.drag_y;
        out.down = vlp.down;
        out.pressed = vlp.pressed;
        out.dragging = vlp.dragging;
        out.released = vlp.released;
        out.clicked = vlp.clicked;
        out.double_clicked = vlp.double_clicked;
        return out;
    }
    return UiBackend::canvas_local_pointer();
}

bool ImGuiUiBackend::canvas_push_transform(std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    if (!vector_surface_.push_transform()) {
        if (error_out)
            *error_out = vector_surface_.last_error();
        vector_surface_.clear_error();
        return false;
    }
    return true;
}

bool ImGuiUiBackend::canvas_pop_transform(std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    if (!vector_surface_.pop_transform()) {
        if (error_out)
            *error_out = vector_surface_.last_error();
        vector_surface_.clear_error();
        return false;
    }
    return true;
}

void ImGuiUiBackend::canvas_reset_transform() {
    if (vector_surface_.active())
        vector_surface_.reset_transform();
}

bool ImGuiUiBackend::canvas_translate(float dx, float dy, std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    vector_surface_.translate(dx, dy);
    return consume_vector_error(error_out);
}

bool ImGuiUiBackend::canvas_rotate(float radians, std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    vector_surface_.rotate(radians);
    return consume_vector_error(error_out);
}

bool ImGuiUiBackend::canvas_scale(float sx, float sy, std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    vector_surface_.scale(sx, sy);
    return consume_vector_error(error_out);
}

std::pair<float, float> ImGuiUiBackend::canvas_to_local(float sx, float sy) const {
    if (vector_surface_.active()) {
        const ImVec2 lp = vector_surface_.to_local(sx, sy);
        return {lp.x, lp.y};
    }
    return {sx, sy};
}

std::pair<float, float> ImGuiUiBackend::canvas_to_screen(float lx, float ly) const {
    if (vector_surface_.active()) {
        const ImVec2 sp = vector_surface_.to_screen(lx, ly);
        return {sp.x, sp.y};
    }
    return {lx, ly};
}

std::pair<float, float> ImGuiUiBackend::canvas_to_surface_pixels(float lx, float ly) const {
    ImVec2 sp(lx, ly);
    if (vector_surface_.active())
        sp = vector_surface_.to_screen(lx, ly);
    ImVec2 origin(0.0f, 0.0f);
    if (active_surface_kind_ == ActiveSurfaceKind::Plot)
        origin = plot_rect_min_;
    else if (active_surface_kind_ == ActiveSurfaceKind::Scene)
        origin = scene_rect_min_;
    else if (!canvas_legacy_mode_)
        origin = canvas_rect_min_;
    return {sp.x - origin.x, sp.y - origin.y};
}

bool ImGuiUiBackend::escape_pressed() const {
    return ImGui::GetCurrentContext() != nullptr && ImGui::IsKeyPressed(ImGuiKey_Escape, false);
}

UiGesturePointer ImGuiUiBackend::gesture_pointer() const {
    UiGesturePointer ptr;
    if (!ImGui::GetCurrentContext())
        return ptr;
    const ImGuiIO& io = ImGui::GetIO();
    const bool valid_mouse = ImGui::IsMousePosValid(&io.MousePos);
    ptr.valid = valid_mouse;
    ptr.hovered = last_canvas_input_.hovered;
    ptr.surface_active = last_canvas_input_.active;

    ImVec2 origin(0.0f, 0.0f);
    ImVec2 rmin(0.0f, 0.0f);
    ImVec2 rmax(0.0f, 0.0f);
    if (active_surface_kind_ == ActiveSurfaceKind::Plot) {
        origin = plot_rect_min_;
        rmin = plot_rect_min_;
        rmax = plot_rect_max_;
    } else if (active_surface_kind_ == ActiveSurfaceKind::Scene) {
        origin = scene_rect_min_;
        rmin = scene_rect_min_;
        rmax = ImVec2(scene_rect_.x + scene_rect_.w, scene_rect_.y + scene_rect_.h);
    } else {
        rmin = canvas_rect_min_;
        rmax = canvas_rect_max_;
        origin = canvas_legacy_mode_ ? ImVec2(0.0f, 0.0f) : canvas_rect_min_;
    }

    if (valid_mouse) {
        ptr.screen_x = io.MousePos.x;
        ptr.screen_y = io.MousePos.y;
        ptr.local_x = io.MousePos.x - origin.x;
        ptr.local_y = io.MousePos.y - origin.y;
    }
    if (active_surface_kind_ != ActiveSurfaceKind::Canvas || !canvas_legacy_mode_) {
        ptr.surface_w = std::max(0.0f, rmax.x - rmin.x);
        ptr.surface_h = std::max(0.0f, rmax.y - rmin.y);
    }
    ptr.left_down = ImGui::IsMouseDown(ImGuiMouseButton_Left);
    ptr.left_pressed = last_canvas_input_.pressed.left;
    ptr.left_released = ImGui::IsMouseReleased(ImGuiMouseButton_Left);
    ptr.right_down = ImGui::IsMouseDown(ImGuiMouseButton_Right);
    ptr.right_pressed = last_canvas_input_.pressed.right;
    ptr.right_released = ImGui::IsMouseReleased(ImGuiMouseButton_Right);
    ptr.escape_pressed = ImGui::IsKeyPressed(ImGuiKey_Escape, false);
    return ptr;
}

void ImGuiUiBackend::suppress_surface_navigation() {
    if (active_surface_kind_ == ActiveSurfaceKind::Plot && plot_style_active_) {
        plot_tool_active_ = true;
        if (ImPlotContext* gp = ImPlot::GetCurrentContext(); gp && gp->CurrentPlot) {
            ImPlotPlot& plot = *gp->CurrentPlot;
            if ((!plot_pan_suppressed_ || !plot_capture_active_) && plot_has_pre_pan_limits_) {
                plot.Axes[ImAxis_X1].SetRange(plot_pre_pan_x_min_, plot_pre_pan_x_max_);
                plot.Axes[ImAxis_Y1].SetRange(plot_pre_pan_y_min_, plot_pre_pan_y_max_);
                plot.Axes[ImAxis_X1].UpdateTransformCache();
                plot.Axes[ImAxis_Y1].UpdateTransformCache();
            }
            if (plot.Initialized) {
                bool any_autofit = false;
                for (int i = 0; i < ImAxis_COUNT; ++i) {
                    if (!plot.Axes[i].IsAutoFitting())
                        plot.Axes[i].FitThisFrame = false;
                    else if (plot.Axes[i].FitThisFrame)
                        any_autofit = true;
                }
                if (!any_autofit)
                    plot.FitThisFrame = false;
            }
            if (!plot_input_map_saved_) {
                saved_plot_input_map_ = gp->InputMap;
                plot_input_map_saved_ = true;
            }
            constexpr int kAllMods = ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiMod_Alt | ImGuiMod_Super;
            gp->InputMap.PanMod = kAllMods;
            gp->InputMap.SelectMod = kAllMods;
            gp->InputMap.ZoomMod = kAllMods;
            gp->InputMap.ZoomRate = 0.0f;
            plot.Held = false;
            plot.Selecting = false;
            plot_pan_suppressed_ = true;
            plot_capture_active_ = true;
        }
    } else if (active_surface_kind_ == ActiveSurfaceKind::Scene && scene_open_ && scene_provider_) {
        scene_provider_->suppress_left_drag_camera();
    }
}

void ImGuiUiBackend::stage_scene_region_gesture(const UiRegionGesture& gesture) {
    if (active_surface_kind_ == ActiveSurfaceKind::Scene && scene_open_ && scene_provider_)
        scene_provider_->stage_region_gesture(gesture);
}

void ImGuiUiBackend::set_next_scene_suppress_left_drag(bool suppress) {
    next_scene_suppress_left_drag_ = suppress;
}

void ImGuiUiBackend::canvas_begin_path() {
    if (vector_surface_.active())
        vector_surface_.begin_path();
}

bool ImGuiUiBackend::canvas_move_to(float x, float y, std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    if (!vector_surface_.move_to(x, y))
        return consume_vector_error(error_out);
    return true;
}

bool ImGuiUiBackend::canvas_line_to(float x, float y, std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    if (!vector_surface_.line_to(x, y))
        return consume_vector_error(error_out);
    return true;
}

bool ImGuiUiBackend::canvas_quad_to(float cx, float cy, float x, float y, std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    if (!vector_surface_.quad_to(cx, cy, x, y))
        return consume_vector_error(error_out);
    return true;
}

bool ImGuiUiBackend::canvas_cubic_to(
    float c1x,
    float c1y,
    float c2x,
    float c2y,
    float x,
    float y,
    std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    if (!vector_surface_.cubic_to(c1x, c1y, c2x, c2y, x, y))
        return consume_vector_error(error_out);
    return true;
}

bool ImGuiUiBackend::canvas_arc(
    float cx,
    float cy,
    float r,
    float a0,
    float a1,
    bool ccw,
    std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    if (!vector_surface_.arc_to(cx, cy, r, a0, a1, ccw))
        return consume_vector_error(error_out);
    return true;
}

void ImGuiUiBackend::canvas_close_path() {
    if (vector_surface_.active())
        (void)vector_surface_.close_path();
}

bool ImGuiUiBackend::canvas_fill(
    std::uint32_t color,
    const UiCanvasFillOptions& opts,
    std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.fill(color, to_vector_fill_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_stroke(
    std::uint32_t color,
    float thickness,
    const UiCanvasStrokeOptions& opts,
    std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.stroke(color, thickness, to_vector_stroke_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

void ImGuiUiBackend::canvas_line(
    float x1,
    float y1,
    float x2,
    float y2,
    std::uint32_t color,
    float thickness) {
    if (thickness <= 0.0f)
        return;
    ImDrawList* dl = acquire_canvas_draw_list(has_canvas_, canvas_clip_min_, canvas_clip_max_);
    if (!dl)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    dl->PushClipRect(canvas_clip_min_, canvas_clip_max_, true);
    dl->AddLine(ImVec2(x1, y1), ImVec2(x2, y2), static_cast<ImU32>(color), thickness);
    dl->PopClipRect();
}

void ImGuiUiBackend::canvas_rect(
    float x,
    float y,
    float w,
    float h,
    std::uint32_t color,
    float thickness) {
    if (thickness <= 0.0f)
        return;
    const ImVec2 p_min(std::min(x, x + w), std::min(y, y + h));
    const ImVec2 p_max(std::max(x, x + w), std::max(y, y + h));
    if (p_max.x <= p_min.x || p_max.y <= p_min.y)
        return;
    ImDrawList* dl = acquire_canvas_draw_list(has_canvas_, canvas_clip_min_, canvas_clip_max_);
    if (!dl)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    dl->PushClipRect(canvas_clip_min_, canvas_clip_max_, true);
    dl->AddRect(p_min, p_max, static_cast<ImU32>(color), 0.0f, thickness, ImDrawFlags_None);
    dl->PopClipRect();
}

void ImGuiUiBackend::canvas_rect_filled(
    float x,
    float y,
    float w,
    float h,
    std::uint32_t color) {
    const ImVec2 p_min(std::min(x, x + w), std::min(y, y + h));
    const ImVec2 p_max(std::max(x, x + w), std::max(y, y + h));
    if (p_max.x <= p_min.x || p_max.y <= p_min.y)
        return;
    ImDrawList* dl = acquire_canvas_draw_list(has_canvas_, canvas_clip_min_, canvas_clip_max_);
    if (!dl)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    dl->PushClipRect(canvas_clip_min_, canvas_clip_max_, true);
    dl->AddRectFilled(p_min, p_max, static_cast<ImU32>(color), 0.0f, ImDrawFlags_None);
    dl->PopClipRect();
}

void ImGuiUiBackend::canvas_circle(
    float cx,
    float cy,
    float r,
    std::uint32_t color,
    float thickness) {
    if (r <= 0.0f || thickness <= 0.0f)
        return;
    ImDrawList* dl = acquire_canvas_draw_list(has_canvas_, canvas_clip_min_, canvas_clip_max_);
    if (!dl)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    dl->PushClipRect(canvas_clip_min_, canvas_clip_max_, true);
    dl->AddCircle(ImVec2(cx, cy), r, static_cast<ImU32>(color), 0, thickness);
    dl->PopClipRect();
}

void ImGuiUiBackend::canvas_circle_filled(
    float cx,
    float cy,
    float r,
    std::uint32_t color) {
    if (r <= 0.0f)
        return;
    ImDrawList* dl = acquire_canvas_draw_list(has_canvas_, canvas_clip_min_, canvas_clip_max_);
    if (!dl)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    dl->PushClipRect(canvas_clip_min_, canvas_clip_max_, true);
    dl->AddCircleFilled(ImVec2(cx, cy), r, static_cast<ImU32>(color), 0);
    dl->PopClipRect();
}

void ImGuiUiBackend::canvas_polyline(
    const std::pair<float, float>* pts,
    std::size_t count,
    std::uint32_t color,
    bool closed,
    float thickness) {
    if (!pts || count < 2 || thickness <= 0.0f)
        return;
    ImDrawList* dl = acquire_canvas_draw_list(has_canvas_, canvas_clip_min_, canvas_clip_max_);
    if (!dl)
        return;

    std::vector<ImVec2> vertices;
    vertices.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        vertices.emplace_back(pts[i].first, pts[i].second);

    if (vector_surface_.active())
        vector_surface_.flush();
    const ImDrawFlags flags = closed ? ImDrawFlags_Closed : ImDrawFlags_None;
    dl->PushClipRect(canvas_clip_min_, canvas_clip_max_, true);
    dl->AddPolyline(
        vertices.data(),
        static_cast<int>(vertices.size()),
        static_cast<ImU32>(color),
        thickness,
        flags);
    dl->PopClipRect();
}

void ImGuiUiBackend::canvas_text(
    float x,
    float y,
    std::string_view text,
    std::uint32_t color,
    bool mono) {
    if (text.empty())
        return;
    ImDrawList* dl = acquire_canvas_draw_list(has_canvas_, canvas_clip_min_, canvas_clip_max_);
    if (!dl)
        return;

    ImFont* raw_font = mono ? look_.mono_font : look_.ui_font;
    ImFont* font = raw_font ? raw_font : ImGui::GetFont();
    const float raw_size = mono ? look_.mono_size : look_.ui_size;
    const float font_size = raw_size > 0.0f ? raw_size : ImGui::GetFontSize();

    if (vector_surface_.active())
        vector_surface_.flush();
    dl->PushClipRect(canvas_clip_min_, canvas_clip_max_, true);
    dl->AddText(
        font,
        font_size,
        ImVec2(x, y),
        static_cast<ImU32>(color),
        text.data(),
        text.data() + text.size());
    dl->PopClipRect();
    if ((color >> 24) != 0u && font) {
        const ImVec2 sz = font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, text.data(), text.data() + text.size());
        record_text_item(text, x, y, x + sz.x, y + sz.y, canvas_clip_min_, canvas_clip_max_, canvas_region_id_, true, false);
    }
}

bool ImGuiUiBackend::canvas_polygon(
    const std::pair<float, float>* pts,
    std::size_t count,
    std::uint32_t color,
    const UiCanvasFillOptions& opts,
    std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    if (!pts || count == 0)
        return true;
    std::vector<ImVec2> vertices;
    vertices.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        vertices.emplace_back(pts[i].first, pts[i].second);
    vector_surface_.clear_error();
    const bool hit = vector_surface_.polygon_filled(vertices, color, to_vector_fill_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_polyline_ex(
    const std::pair<float, float>* pts,
    std::size_t count,
    std::uint32_t color,
    bool closed,
    float thickness,
    const UiCanvasStrokeOptions& opts,
    bool has_opts,
    std::string* error_out) {
    if (use_legacy_canvas_path(has_opts)) {
        if (vector_surface_.active())
            vector_surface_.flush();
        canvas_polyline(pts, count, color, closed, thickness);
        return true;
    }
    if (!require_active_vector_surface(error_out))
        return false;
    if (!pts || count == 0)
        return true;
    std::vector<ImVec2> vertices;
    vertices.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        vertices.emplace_back(pts[i].first, pts[i].second);
    vector_surface_.clear_error();
    const bool hit = vector_surface_.polyline_stroked(vertices, closed, color, thickness, to_vector_stroke_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_line_ex(
    float x1,
    float y1,
    float x2,
    float y2,
    std::uint32_t color,
    float thickness,
    const UiCanvasStrokeOptions& opts,
    bool has_opts,
    std::string* error_out) {
    if (use_legacy_canvas_path(has_opts)) {
        if (vector_surface_.active())
            vector_surface_.flush();
        canvas_line(x1, y1, x2, y2, color, thickness);
        return true;
    }
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.line(x1, y1, x2, y2, color, thickness, to_vector_stroke_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_bezier_cubic(
    float x0,
    float y0,
    float c1x,
    float c1y,
    float c2x,
    float c2y,
    float x3,
    float y3,
    std::uint32_t color,
    float thickness,
    const UiCanvasStrokeOptions& opts,
    std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.bezier_cubic(
        x0, y0, c1x, c1y, c2x, c2y, x3, y3, color, thickness, to_vector_stroke_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_bezier_quad(
    float x0,
    float y0,
    float cx,
    float cy,
    float x2,
    float y2,
    std::uint32_t color,
    float thickness,
    const UiCanvasStrokeOptions& opts,
    std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.bezier_quad(
        x0, y0, cx, cy, x2, y2, color, thickness, to_vector_stroke_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_rect_ex(
    float x,
    float y,
    float w,
    float h,
    std::uint32_t color,
    float thickness,
    const UiCanvasStrokeOptions& opts,
    bool has_opts,
    std::string* error_out) {
    if (use_legacy_canvas_path(has_opts)) {
        if (vector_surface_.active())
            vector_surface_.flush();
        canvas_rect(x, y, w, h, color, thickness);
        return true;
    }
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.rect_stroked(x, y, w, h, color, thickness, to_vector_stroke_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_rect_filled_ex(
    float x,
    float y,
    float w,
    float h,
    std::uint32_t color,
    const UiCanvasFillOptions& opts,
    bool has_opts,
    std::string* error_out) {
    if (use_legacy_canvas_path(has_opts)) {
        if (vector_surface_.active())
            vector_surface_.flush();
        canvas_rect_filled(x, y, w, h, color);
        return true;
    }
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.rect_filled(x, y, w, h, color, to_vector_fill_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_rounded_rect(
    float x,
    float y,
    float w,
    float h,
    float r,
    std::uint32_t color,
    float thickness,
    const UiCanvasStrokeOptions& opts,
    std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.rounded_rect_stroked(
        x, y, w, h, r, color, thickness, to_vector_stroke_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_rounded_rect_filled(
    float x,
    float y,
    float w,
    float h,
    float r,
    std::uint32_t color,
    const UiCanvasFillOptions& opts,
    std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.rounded_rect_filled(x, y, w, h, r, color, to_vector_fill_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_circle_ex(
    float cx,
    float cy,
    float r,
    std::uint32_t color,
    float thickness,
    const UiCanvasStrokeOptions& opts,
    bool has_opts,
    std::string* error_out) {
    if (use_legacy_canvas_path(has_opts)) {
        if (vector_surface_.active())
            vector_surface_.flush();
        canvas_circle(cx, cy, r, color, thickness);
        return true;
    }
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.circle_stroked(cx, cy, r, color, thickness, to_vector_stroke_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_circle_filled_ex(
    float cx,
    float cy,
    float r,
    std::uint32_t color,
    const UiCanvasFillOptions& opts,
    bool has_opts,
    std::string* error_out) {
    if (use_legacy_canvas_path(has_opts)) {
        if (vector_surface_.active())
            vector_surface_.flush();
        canvas_circle_filled(cx, cy, r, color);
        return true;
    }
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.circle_filled(cx, cy, r, color, to_vector_fill_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_ellipse(
    float cx,
    float cy,
    float rx,
    float ry,
    std::uint32_t color,
    float thickness,
    const UiCanvasStrokeOptions& opts,
    std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.ellipse_stroked(cx, cy, rx, ry, color, thickness, to_vector_stroke_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_ellipse_filled(
    float cx,
    float cy,
    float rx,
    float ry,
    std::uint32_t color,
    const UiCanvasFillOptions& opts,
    std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const bool hit = vector_surface_.ellipse_filled(cx, cy, rx, ry, color, to_vector_fill_opts(opts));
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

bool ImGuiUiBackend::canvas_text_ex(
    float x,
    float y,
    std::string_view text,
    std::uint32_t color,
    const UiCanvasTextOptions& opts,
    bool has_table_opts,
    std::string* error_out) {
    if (use_legacy_canvas_path(has_table_opts)) {
        if (vector_surface_.active())
            vector_surface_.flush();
        canvas_text(x, y, text, color, opts.mono);
        return true;
    }
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    const TextOptions topts = resolve_vector_text_options(opts);
    const bool hit = vector_surface_.draw_text(x, y, text, color, topts);
    if (!vector_surface_.has_error() && !text.empty() && (color >> 24) != 0u) {
        const ImVec2 sz = vector_surface_.measure_text(text, topts);
        const float ax = std::isfinite(topts.align_x) ? topts.align_x : 0.0f;
        const float ay = std::isfinite(topts.align_y) ? topts.align_y : 0.0f;
        const float lx0 = x - sz.x * ax;
        const float ly0 = y - sz.y * ay;
        const float lx1 = lx0 + sz.x;
        const float ly1 = ly0 + sz.y;
        const ImVec2 p0 = vector_surface_.to_screen(lx0, ly0);
        const ImVec2 p1 = vector_surface_.to_screen(lx1, ly0);
        const ImVec2 p2 = vector_surface_.to_screen(lx1, ly1);
        const ImVec2 p3 = vector_surface_.to_screen(lx0, ly1);
        const float sx0 = std::min({p0.x, p1.x, p2.x, p3.x});
        const float sy0 = std::min({p0.y, p1.y, p2.y, p3.y});
        const float sx1 = std::max({p0.x, p1.x, p2.x, p3.x});
        const float sy1 = std::max({p0.y, p1.y, p2.y, p3.y});
        const bool allow_outside = (active_surface_kind_ != ActiveSurfaceKind::Canvas);
        record_text_item(
            text,
            sx0,
            sy0,
            sx1,
            sy1,
            active_surface_clip_min(),
            active_surface_clip_max(),
            active_surface_region_id(),
            true,
            allow_outside);
    }
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return true;
}

std::pair<float, float> ImGuiUiBackend::canvas_text_size(
    std::string_view text,
    const UiCanvasTextOptions& opts) const {
    const ImVec2 sz = vector_surface_.measure_text(text, resolve_vector_text_options(opts));
    return {sz.x, sz.y};
}

void ImGuiUiBackend::canvas_image(
    float x,
    float y,
    float w,
    float h,
    int img_w,
    int img_h,
    const std::uint32_t* rgba_pixels,
    bool border) {
    if (!rgba_pixels || img_w <= 0 || img_h <= 0)
        return;
    ImDrawList* dl = active_surface_draw_list();
    if (!dl)
        return;
    const ImVec2 clip_min = active_surface_clip_min();
    const ImVec2 clip_max = active_surface_clip_max();

    if (use_legacy_canvas_path(false)) {
        const ImVec2 p_min(std::min(x, x + w), std::min(y, y + h));
        const ImVec2 p_max(std::max(x, x + w), std::max(y, y + h));
        if (p_max.x <= p_min.x || p_max.y <= p_min.y)
            return;
        if (vector_surface_.active())
            vector_surface_.flush();
        draw_rgba_image(dl, clip_min, clip_max, p_min, p_max, img_w, img_h, rgba_pixels, border);
        return;
    }
    if (!vector_surface_.active())
        return;

    const float x0 = std::min(x, x + w);
    const float x1 = std::max(x, x + w);
    const float y0 = std::min(y, y + h);
    const float y1 = std::max(y, y + h);
    if (x1 <= x0 || y1 <= y0)
        return;

    vector_surface_.flush();

    const Affine2D& m = vector_surface_.current_transform();
    const bool axis_aligned_pos =
        std::fabs(m.b) < 1e-5f && std::fabs(m.c) < 1e-5f &&
        m.a > 0.0f && m.d > 0.0f;
    if (axis_aligned_pos) {
        const ImVec2 s0 = vector_surface_.to_screen(x0, y0);
        const ImVec2 s1 = vector_surface_.to_screen(x1, y1);
        if (s1.x <= s0.x || s1.y <= s0.y)
            return;
        draw_rgba_image(dl, clip_min, clip_max, s0, s1, img_w, img_h, rgba_pixels, border);
        return;
    }

    const bool flip_winding = (m.a * m.d - m.b * m.c) < 0.0f;
    const std::size_t total_pixels =
        static_cast<std::size_t>(img_w) * static_cast<std::size_t>(img_h);
    dl->PushClipRect(clip_min, clip_max, true);
    if (total_pixels > kTextureUploadMinPixels && image_pool_ != nullptr) {
        if (ImTextureData* tex = image_pool_->acquire(img_w, img_h, rgba_pixels)) {
            const ImVec2 c0 = vector_surface_.to_screen(x0, y0);
            const ImVec2 c1 = vector_surface_.to_screen(x1, y0);
            const ImVec2 c2 = vector_surface_.to_screen(x1, y1);
            const ImVec2 c3 = vector_surface_.to_screen(x0, y1);
            if (flip_winding) {
                dl->AddImageQuad(
                    tex->GetTexRef(),
                    c0, c3, c2, c1,
                    ImVec2(0.0f, 0.0f), ImVec2(0.0f, 1.0f), ImVec2(1.0f, 1.0f), ImVec2(1.0f, 0.0f));
            } else {
                dl->AddImageQuad(
                    tex->GetTexRef(),
                    c0, c1, c2, c3,
                    ImVec2(0.0f, 0.0f), ImVec2(1.0f, 0.0f), ImVec2(1.0f, 1.0f), ImVec2(0.0f, 1.0f));
            }
            if (border) {
                const ImU32 rule_col = look_.rule ? look_.rule : sternbild::col::rule;
                if (flip_winding)
                    dl->AddQuad(c0, c3, c2, c1, rule_col, 1.0f);
                else
                    dl->AddQuad(c0, c1, c2, c3, rule_col, 1.0f);
            }
            dl->PopClipRect();
            return;
        }
    }

    const float disp_w = x1 - x0;
    const float disp_h = y1 - y0;
    const float cw = disp_w / static_cast<float>(img_w);
    const float ch = disp_h / static_cast<float>(img_h);
    const bool allow_vtx_offset = (dl->Flags & ImDrawListFlags_AllowVtxOffset) != 0;

    for (int r = 0; r < img_h; ++r) {
        const float ly0 = y0 + static_cast<float>(r) * ch;
        const float ly1 = y0 + static_cast<float>(r + 1) * ch;
        const std::uint32_t* row =
            rgba_pixels + static_cast<std::size_t>(r) * static_cast<std::size_t>(img_w);
        int c = 0;
        while (c < img_w) {
            const std::uint32_t col = row[c];
            int c_end = c + 1;
            while (c_end < img_w && row[c_end] == col)
                ++c_end;
            if ((col & 0xff000000u) != 0u) {
                if constexpr (sizeof(ImDrawIdx) == 2) {
                    if (!allow_vtx_offset &&
                        static_cast<std::size_t>(dl->_VtxCurrentIdx) + 4u > 65535u) {
                        c = img_w;
                        r = img_h;
                        break;
                    }
                }
                const float lx0 = x0 + static_cast<float>(c) * cw;
                const float lx1 = x0 + static_cast<float>(c_end) * cw;
                const ImVec2 q0 = vector_surface_.to_screen(lx0, ly0);
                const ImVec2 q1 = vector_surface_.to_screen(lx1, ly0);
                const ImVec2 q2 = vector_surface_.to_screen(lx1, ly1);
                const ImVec2 q3 = vector_surface_.to_screen(lx0, ly1);
                if (flip_winding)
                    dl->AddQuadFilled(q0, q3, q2, q1, static_cast<ImU32>(col));
                else
                    dl->AddQuadFilled(q0, q1, q2, q3, static_cast<ImU32>(col));
            }
            c = c_end;
        }
    }
    if (border) {
        const ImU32 rule_col = look_.rule ? look_.rule : sternbild::col::rule;
        const ImVec2 c0 = vector_surface_.to_screen(x0, y0);
        const ImVec2 c1 = vector_surface_.to_screen(x1, y0);
        const ImVec2 c2 = vector_surface_.to_screen(x1, y1);
        const ImVec2 c3 = vector_surface_.to_screen(x0, y1);
        if (flip_winding)
            dl->AddQuad(c0, c3, c2, c1, rule_col, 1.0f);
        else
            dl->AddQuad(c0, c1, c2, c3, rule_col, 1.0f);
    }
    dl->PopClipRect();
}

void ImGuiUiBackend::canvas_image_ex(
    float x,
    float y,
    float w,
    float h,
    int img_w,
    int img_h,
    const std::uint32_t* rgba_pixels,
    const UiImageOptions& opts) {
    canvas_image(x, y, w, h, img_w, img_h, rgba_pixels, opts.border);
    if (!opts.key.has_value())
        return;
    ImDrawList* dl = active_surface_draw_list();
    if (!dl)
        return;
    const ImVec2 clip_min = active_surface_clip_min();
    const ImVec2 clip_max = active_surface_clip_max();
    const float x0 = std::min(x, x + w);
    const float x1 = std::max(x, x + w);
    const float y0 = std::min(y, y + h);
    const float y1 = std::max(y, y + h);
    if (x1 <= x0 || y1 <= y0)
        return;

    const std::string space = opts.key_space.empty() ? std::string("default") : opts.key_space;
    const ImGuiIO& io = ImGui::GetIO();
    const bool pointer_in_canvas =
        (last_canvas_input_.hovered || last_canvas_input_.clicked.left) &&
        ImGui::IsMousePosValid(&io.MousePos) &&
        io.MousePos.x >= clip_min.x && io.MousePos.x <= clip_max.x &&
        io.MousePos.y >= clip_min.y && io.MousePos.y <= clip_max.y;

    bool hit = false;
    if (use_legacy_canvas_path(false)) {
        if (pointer_in_canvas &&
            io.MousePos.x >= x0 && io.MousePos.x <= x1 &&
            io.MousePos.y >= y0 && io.MousePos.y <= y1) {
            hit = true;
        }
    } else if (vector_surface_.active()) {
        const Affine2D& m = vector_surface_.current_transform();
        const float det = m.a * m.d - m.b * m.c;
        if (pointer_in_canvas && std::fabs(det) > 1e-8f) {
            const ImVec2 lp = vector_surface_.to_local(io.MousePos.x, io.MousePos.y);
            if (lp.x >= x0 && lp.x <= x1 && lp.y >= y0 && lp.y <= y1)
                hit = true;
        }
    }

    std::optional<UiPickData> jh;
    std::optional<UiPickData> jc;
    if (hit) {
        UiPickData pk;
        pk.key = *opts.key;
        pk.space = space;
        pk.panel = panel_id_;
        if (auto iv = opts.key->as_int()) {
            pk.index = *iv;
            pk.row = *iv;
        }
        pk.x = static_cast<double>(last_canvas_input_.x);
        pk.y = static_cast<double>(last_canvas_input_.y);
        if (last_canvas_input_.hovered) {
            last_mark_pick_.hover_pick = pk;
            jh = pk;
        }
        if (last_canvas_input_.clicked.left && opts.selectable) {
            last_mark_pick_.click_pick = pk;
            jc = std::move(pk);
        }
    }

    if (use_legacy_canvas_path(false)) {
        draw_image_rect_highlights(
            dl, clip_min, clip_max, ImVec2(x0, y0), ImVec2(x1, y1),
            space, opts.key, img_w, img_h, opts.auto_highlight, jh, jc);
    } else if (vector_surface_.active()) {
        const Affine2D& m = vector_surface_.current_transform();
        const bool axis_aligned_pos =
            std::fabs(m.b) < 1e-5f && std::fabs(m.c) < 1e-5f && m.a > 0.0f && m.d > 0.0f;
        if (axis_aligned_pos) {
            draw_image_rect_highlights(
                dl, clip_min, clip_max,
                vector_surface_.to_screen(x0, y0), vector_surface_.to_screen(x1, y1),
                space, opts.key, img_w, img_h, opts.auto_highlight, jh, jc);
        } else {
            draw_image_quad_highlights(
                dl, clip_min, clip_max,
                vector_surface_.to_screen(x0, y0),
                vector_surface_.to_screen(x1, y0),
                vector_surface_.to_screen(x1, y1),
                vector_surface_.to_screen(x0, y1),
                space, opts.key, img_w, img_h, opts.auto_highlight, jh, jc);
        }
    }
}

UiSourceMarkPick ImGuiUiBackend::canvas_image_source(
    float x,
    float y,
    float w,
    float h,
    const UiSourceImageRequest& req) {
    UiSourceMarkPick pick;
    ImDrawList* dl = active_surface_draw_list();
    if (!dl)
        return pick;
    const ImVec2 clip_min = active_surface_clip_min();
    const ImVec2 clip_max = active_surface_clip_max();

    const std::string widget_key =
        "cimg:" + std::to_string(active_surface_region_id()) + ":" + std::to_string(canvas_source_image_seq_++) +
        ":" + req.source.source_id;
    int parsed_w = 0;
    int parsed_h = 0;
    int channels = 1;
    bool chw = false;
    (void)parse_ui_source_image_dims(req.source, /*scalar_only=*/false, &parsed_w, &parsed_h, &channels, &chw);

    ImTextureRef tex_ref;
    int img_w = 0;
    int img_h = 0;
    if (!resolve_source_texture_ref(widget_key, req, &tex_ref, &img_w, &img_h))
        return pick;

    auto emit_pick_uv = [&](float u, float v) {
        if (img_w <= 0 || img_h <= 0 || !std::isfinite(u) || !std::isfinite(v))
            return;
        if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f)
            return;
        const int tx = std::clamp(static_cast<int>(std::floor(u * static_cast<float>(img_w))), 0, img_w - 1);
        const int ty = std::clamp(static_cast<int>(std::floor(v * static_cast<float>(img_h))), 0, img_h - 1);
        UiPickData pk = build_source_texel_pick(req, widget_key, img_w, img_h, channels, tx, ty);
        if (last_canvas_input_.hovered)
            pick.hover_pick = pk;
        if (last_canvas_input_.clicked.left && req.selectable)
            pick.click_pick = std::move(pk);
    };

    const std::string resolved_space = !req.key_space.empty() ? req.key_space : req.source.source_id;
    const ImGuiIO& io = ImGui::GetIO();
    const bool pointer_in_canvas =
        (last_canvas_input_.hovered || last_canvas_input_.clicked.left) &&
        ImGui::IsMousePosValid(&io.MousePos) &&
        io.MousePos.x >= clip_min.x && io.MousePos.x <= clip_max.x &&
        io.MousePos.y >= clip_min.y && io.MousePos.y <= clip_max.y;

    if (use_legacy_canvas_path(false)) {
        const ImVec2 p_min(std::min(x, x + w), std::min(y, y + h));
        const ImVec2 p_max(std::max(x, x + w), std::max(y, y + h));
        if (p_max.x <= p_min.x || p_max.y <= p_min.y)
            return pick;
        if (vector_surface_.active())
            vector_surface_.flush();
        draw_source_texture_rect(dl, clip_min, clip_max, p_min, p_max, tex_ref, img_w, img_h, req.border);
        if (pointer_in_canvas &&
            io.MousePos.x >= p_min.x && io.MousePos.x < p_max.x &&
            io.MousePos.y >= p_min.y && io.MousePos.y < p_max.y) {
            emit_pick_uv(
                (io.MousePos.x - p_min.x) / (p_max.x - p_min.x),
                (io.MousePos.y - p_min.y) / (p_max.y - p_min.y));
        }
        draw_image_rect_highlights(
            dl, clip_min, clip_max, p_min, p_max,
            resolved_space, req.key, img_w, img_h, req.auto_highlight,
            pick.hover_pick, pick.click_pick);
        return pick;
    }
    if (!vector_surface_.active())
        return pick;

    const float x0 = std::min(x, x + w);
    const float x1 = std::max(x, x + w);
    const float y0 = std::min(y, y + h);
    const float y1 = std::max(y, y + h);
    if (x1 <= x0 || y1 <= y0)
        return pick;

    vector_surface_.flush();

    const Affine2D& m = vector_surface_.current_transform();
    const bool axis_aligned_pos =
        std::fabs(m.b) < 1e-5f && std::fabs(m.c) < 1e-5f &&
        m.a > 0.0f && m.d > 0.0f;
    ImVec2 s0(0.0f, 0.0f);
    ImVec2 s1(0.0f, 0.0f);
    ImVec2 q0(0.0f, 0.0f);
    ImVec2 q1(0.0f, 0.0f);
    ImVec2 q2(0.0f, 0.0f);
    ImVec2 q3(0.0f, 0.0f);
    if (axis_aligned_pos) {
        s0 = vector_surface_.to_screen(x0, y0);
        s1 = vector_surface_.to_screen(x1, y1);
        if (s1.x <= s0.x || s1.y <= s0.y)
            return pick;
        draw_source_texture_rect(dl, clip_min, clip_max, s0, s1, tex_ref, img_w, img_h, req.border);
    } else {
        q0 = vector_surface_.to_screen(x0, y0);
        q1 = vector_surface_.to_screen(x1, y0);
        q2 = vector_surface_.to_screen(x1, y1);
        q3 = vector_surface_.to_screen(x0, y1);
        draw_source_texture_quad(dl, clip_min, clip_max, q0, q1, q2, q3, tex_ref, img_w, img_h, req.border);
    }

    const float det = m.a * m.d - m.b * m.c;
    if (pointer_in_canvas && std::fabs(det) > 1e-8f) {
        const ImVec2 lp = vector_surface_.to_local(io.MousePos.x, io.MousePos.y);
        if (lp.x >= x0 && lp.x < x1 && lp.y >= y0 && lp.y < y1) {
            emit_pick_uv((lp.x - x0) / (x1 - x0), (lp.y - y0) / (y1 - y0));
        }
    }

    if (axis_aligned_pos) {
        draw_image_rect_highlights(
            dl, clip_min, clip_max, s0, s1,
            resolved_space, req.key, img_w, img_h, req.auto_highlight,
            pick.hover_pick, pick.click_pick);
    } else {
        draw_image_quad_highlights(
            dl, clip_min, clip_max, q0, q1, q2, q3,
            resolved_space, req.key, img_w, img_h, req.auto_highlight,
            pick.hover_pick, pick.click_pick);
    }
    return pick;
}

bool ImGuiUiBackend::canvas_mark(
    float x,
    float y,
    float w,
    float h,
    const UiCanvasMarkOptions& opts,
    std::string* error_out) {
    if (!require_active_vector_surface(error_out))
        return false;
    vector_surface_.clear_error();
    FillOptions fopts;
    fopts.id = opts.id;
    fopts.hit_padding = opts.hit_padding;
    fopts.test_hit = true;
    const bool hit = vector_surface_.rect_filled(x, y, w, h, 0u, fopts);
    if (!consume_vector_error(error_out))
        return false;
    record_canvas_mark_hit_and_highlight(opts.key, opts.key_space, opts.auto_highlight, opts.selectable, hit);
    return hit;
}

// ---- Embedded GPU scene viewports ------------------------------------------

void ImGuiUiBackend::abort_from_checkpoint(void* user) {
    if (user)
        static_cast<ImGuiUiBackend*>(user)->scene_abort();
}

bool ImGuiUiBackend::scene_begin(
    std::string_view id,
    float w,
    float h,
    const UiSceneOpts& opts) {
    before_item();

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float eff_w = std::max(1.0f, w <= 0.0f ? avail.x : w);
    const float eff_h = std::max(1.0f, h <= 0.0f ? avail.y : h);
    const std::string id_str = id.empty() ? std::string("##scene") : std::string(id);

    if (opts.delegate) {
        if (!scene_delegate_hook_ || !*scene_delegate_hook_)
            return false;
        const ImVec2 rmin = ImGui::GetCursorScreenPos();
        const ImVec2 rmax(rmin.x + eff_w, rmin.y + eff_h);
        if (!(*scene_delegate_hook_)(rmin.x, rmin.y, rmax.x, rmax.y))
            return false;
        record_rect_item("scene", id_str, rmin, rmax);
        scene_rect_min_ = rmin;
        scene_rect_ = UiCanvasRect{rmin.x, rmin.y, eff_w, eff_h};
        scene_clip_min_ = ImVec2(std::max(rmin.x, panel_min_.x), std::max(rmin.y, panel_min_.y));
        scene_clip_max_ = ImVec2(std::min(rmax.x, panel_max_.x), std::min(rmax.y, panel_max_.y));
        scene_draw_list_ = nullptr;
        scene_splitter_active_ = false;
        scene_delegated_ = true;
        scene_open_ = true;
        last_scene_input_ = UiSceneInput{};
        return true;
    }

    const std::string btn_id = "##scene_vp_" + id_str;

    ImGui::InvisibleButton(
        btn_id.c_str(),
        ImVec2(eff_w, eff_h),
        ImGuiButtonFlags_MouseButtonLeft |
            ImGuiButtonFlags_MouseButtonRight |
            ImGuiButtonFlags_MouseButtonMiddle);
    const ImVec2 rmin = ImGui::GetItemRectMin();
    const ImVec2 rmax = ImGui::GetItemRectMax();

    const UiCanvasInput canvas_inp = capture_last_item_canvas_input(rmin, rmax);
    record_rect_item("scene", id_str, rmin, rmax);

    scene_rect_min_ = rmin;
    scene_rect_ = UiCanvasRect{rmin.x, rmin.y, std::max(1.0f, rmax.x - rmin.x), std::max(1.0f, rmax.y - rmin.y)};
    scene_clip_min_ = ImVec2(std::max(rmin.x, panel_min_.x), std::max(rmin.y, panel_min_.y));
    scene_clip_max_ = ImVec2(std::min(rmax.x, panel_max_.x), std::min(rmax.y, panel_max_.y));

    fallback_center_x_ = opts.center_x.value_or(0.0);
    fallback_center_y_ = opts.center_y.value_or(0.0);
    fallback_half_height_ = (opts.half_height.has_value() && *opts.half_height > 0.0)
        ? *opts.half_height
        : 1.25;
    fallback_y_down_ = opts.y_down.value_or(false);

    const bool suppress_left_drag = next_scene_suppress_left_drag_;
    next_scene_suppress_left_drag_ = false;
    if (scene_provider_) {
        scene_provider_->set_next_suppress_left_drag(suppress_left_drag);
        UiSceneProvider::BeginResult res =
            scene_provider_->begin_viewport(panel_id_, id_str, rmin, rmax, opts, canvas_inp, look_);
        if (!res.ok)
            return false;
        last_scene_input_ = std::move(res.input);
    } else {
        last_scene_input_ = UiSceneInput{};
        last_scene_input_.canvas = canvas_inp;
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    scene_draw_list_ = dl;
    scene_splitter_active_ = false;
    if (dl) {
        dl->PushClipRect(scene_clip_min_, scene_clip_max_, true);
        scene_splitter_.Split(dl, 2);
        scene_splitter_.SetCurrentChannel(dl, 1);
        scene_splitter_active_ = true;
    }
    scene_open_ = true;
    scene_region_id_ = next_region_id_++;

    // Bind VectorSurface to the scene overlay channel (channel 1) in viewport-local pixels.
    last_canvas_input_ = last_scene_input_.canvas;
    canvas_legacy_mode_ = false;
    canvas_vector_finished_ = false;
    canvas_saved_hit_.clear();
    active_surface_kind_ = ActiveSurfaceKind::Scene;
    ImDrawList* vec_dl =
        (dl && scene_clip_max_.x > scene_clip_min_.x && scene_clip_max_.y > scene_clip_min_.y)
            ? dl
            : nullptr;
    const VectorPointerScreen ptr = make_vector_pointer(rmin, last_canvas_input_);
    vector_surface_.begin(vec_dl, scene_clip_min_, scene_clip_max_, rmin, ptr);

    caliper_host::UiCheckpoint::set_active_scene(true, &ImGuiUiBackend::abort_from_checkpoint, this);
    return true;
}

void ImGuiUiBackend::scene_points(std::string_view id, const UiScenePoints& pts) {
    if (!scene_open_ || !scene_provider_)
        return;
    // The scene host copies these arrays into its batch for the frame.
    scene_staged_bytes_ += pts.count * (3 * sizeof(float) + (pts.colors ? sizeof(std::uint32_t) : 0) +
                                        (pts.radii ? sizeof(float) : 0)) +
                           pts.keys.size() * sizeof(UiPickKey);
    scene_provider_->stage_points(id, pts);
}

void ImGuiUiBackend::scene_lines(std::string_view id, const UiSceneLines& lines) {
    if (!scene_open_ || !scene_provider_)
        return;
    scene_staged_bytes_ += lines.count * (3 * sizeof(float) + (lines.colors ? sizeof(std::uint32_t) : 0)) +
                           lines.keys.size() * sizeof(UiPickKey);
    scene_provider_->stage_lines(id, lines);
}

void ImGuiUiBackend::scene_points_source(std::string_view id, const UiSceneSourcePoints& pts) {
    if (!scene_open_ || !scene_provider_)
        return;
    scene_provider_->stage_points_source(id, pts);
}

void ImGuiUiBackend::scene_lines_source(std::string_view id, const UiSceneSourceLines& lines) {
    if (!scene_open_ || !scene_provider_)
        return;
    scene_provider_->stage_lines_source(id, lines);
}

UiCanvasRect ImGuiUiBackend::scene_rect() const {
    return scene_rect_;
}

UiSceneInput ImGuiUiBackend::scene_input() const {
    return last_scene_input_;
}

std::pair<float, float> ImGuiUiBackend::scene_world_to_pixels(double x, double y, double z) const {
    if (scene_provider_)
        return scene_provider_->world_to_pixels(x, y, z);
    const double w = std::max(1.0, static_cast<double>(scene_rect_.w));
    const double h = std::max(1.0, static_cast<double>(scene_rect_.h));
    const double aspect = w / h;
    const double half_h = std::max(1e-9, fallback_half_height_);
    const double half_w = half_h * aspect;
    const double nx = (x - fallback_center_x_) / half_w;
    const double ny = (fallback_y_down_ ? (fallback_center_y_ - y) : (y - fallback_center_y_)) / half_h;
    const float px = static_cast<float>((nx + 1.0) * 0.5 * w);
    const float py = static_cast<float>((1.0 - ny) * 0.5 * h);
    return {px, py};
}

std::tuple<double, double, double> ImGuiUiBackend::scene_pixels_to_world(float px, float py, double z) const {
    if (scene_provider_)
        return scene_provider_->pixels_to_world(px, py, z);
    const double w = std::max(1.0, static_cast<double>(scene_rect_.w));
    const double h = std::max(1.0, static_cast<double>(scene_rect_.h));
    const double aspect = w / h;
    const double half_h = std::max(1e-9, fallback_half_height_);
    const double half_w = half_h * aspect;
    const double nx = (static_cast<double>(px) / w) * 2.0 - 1.0;
    const double ny = 1.0 - (static_cast<double>(py) / h) * 2.0;
    const double wx = fallback_center_x_ + nx * half_w;
    const double wy = fallback_y_down_
        ? (fallback_center_y_ - ny * half_h)
        : (fallback_center_y_ + ny * half_h);
    return {wx, wy, z};
}

void ImGuiUiBackend::scene_draw_line(
    float x1,
    float y1,
    float x2,
    float y2,
    std::uint32_t color,
    float thickness) {
    if (!scene_open_ || !scene_draw_list_ || thickness <= 0.0f)
        return;
    if (scene_clip_max_.x <= scene_clip_min_.x || scene_clip_max_.y <= scene_clip_min_.y)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    scene_draw_list_->AddLine(
        ImVec2(scene_rect_min_.x + x1, scene_rect_min_.y + y1),
        ImVec2(scene_rect_min_.x + x2, scene_rect_min_.y + y2),
        static_cast<ImU32>(color),
        thickness);
}

void ImGuiUiBackend::scene_draw_rect(
    float x,
    float y,
    float w,
    float h,
    std::uint32_t color,
    float thickness) {
    if (!scene_open_ || !scene_draw_list_ || thickness <= 0.0f)
        return;
    if (scene_clip_max_.x <= scene_clip_min_.x || scene_clip_max_.y <= scene_clip_min_.y)
        return;
    const ImVec2 p_min(scene_rect_min_.x + std::min(x, x + w), scene_rect_min_.y + std::min(y, y + h));
    const ImVec2 p_max(scene_rect_min_.x + std::max(x, x + w), scene_rect_min_.y + std::max(y, y + h));
    if (p_max.x <= p_min.x || p_max.y <= p_min.y)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    // Dear ImGui 1.92.8+ AddRect signature: (p_min, p_max, col, rounding, thickness, flags).
    scene_draw_list_->AddRect(p_min, p_max, static_cast<ImU32>(color), 0.0f, thickness, ImDrawFlags_None);
}

void ImGuiUiBackend::scene_draw_rect_filled(
    float x,
    float y,
    float w,
    float h,
    std::uint32_t color) {
    if (!scene_open_ || !scene_draw_list_)
        return;
    if (scene_clip_max_.x <= scene_clip_min_.x || scene_clip_max_.y <= scene_clip_min_.y)
        return;
    const ImVec2 p_min(scene_rect_min_.x + std::min(x, x + w), scene_rect_min_.y + std::min(y, y + h));
    const ImVec2 p_max(scene_rect_min_.x + std::max(x, x + w), scene_rect_min_.y + std::max(y, y + h));
    if (p_max.x <= p_min.x || p_max.y <= p_min.y)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    scene_draw_list_->AddRectFilled(p_min, p_max, static_cast<ImU32>(color), 0.0f, ImDrawFlags_None);
}

void ImGuiUiBackend::scene_draw_circle(
    float cx,
    float cy,
    float r,
    std::uint32_t color,
    float thickness) {
    if (!scene_open_ || !scene_draw_list_ || r <= 0.0f || thickness <= 0.0f)
        return;
    if (scene_clip_max_.x <= scene_clip_min_.x || scene_clip_max_.y <= scene_clip_min_.y)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    scene_draw_list_->AddCircle(
        ImVec2(scene_rect_min_.x + cx, scene_rect_min_.y + cy),
        r,
        static_cast<ImU32>(color),
        0,
        thickness);
}

void ImGuiUiBackend::scene_draw_circle_filled(
    float cx,
    float cy,
    float r,
    std::uint32_t color) {
    if (!scene_open_ || !scene_draw_list_ || r <= 0.0f)
        return;
    if (scene_clip_max_.x <= scene_clip_min_.x || scene_clip_max_.y <= scene_clip_min_.y)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    scene_draw_list_->AddCircleFilled(
        ImVec2(scene_rect_min_.x + cx, scene_rect_min_.y + cy),
        r,
        static_cast<ImU32>(color),
        0);
}

void ImGuiUiBackend::scene_draw_text(
    float x,
    float y,
    std::string_view text,
    std::uint32_t color,
    bool mono) {
    if (!scene_open_ || !scene_draw_list_ || text.empty())
        return;
    if (scene_clip_max_.x <= scene_clip_min_.x || scene_clip_max_.y <= scene_clip_min_.y)
        return;
    if (vector_surface_.active())
        vector_surface_.flush();
    ImFont* raw_font = mono ? look_.mono_font : look_.ui_font;
    ImFont* font = raw_font ? raw_font : ImGui::GetFont();
    const float raw_size = mono ? look_.mono_size : look_.ui_size;
    const float font_size = raw_size > 0.0f ? raw_size : ImGui::GetFontSize();
    const ImVec2 pos(scene_rect_min_.x + x, scene_rect_min_.y + y);
    scene_draw_list_->AddText(
        font,
        font_size,
        pos,
        static_cast<ImU32>(color),
        text.data(),
        text.data() + text.size());
    if ((color >> 24) != 0u && font) {
        const ImVec2 sz = font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, text.data(), text.data() + text.size());
        record_text_item(
            text, pos.x, pos.y, pos.x + sz.x, pos.y + sz.y, scene_clip_min_, scene_clip_max_, scene_region_id_, true, true);
    }
}

void ImGuiUiBackend::scene_pre_render(
    const std::vector<UiStateWrite>& state_writes,
    const std::optional<UiPickWrite>& pick_write,
    const std::vector<UiCursorWrite>& cursor_writes) {
    if (!scene_open_ || !scene_provider_)
        return;
    scene_provider_->pre_render_writes(panel_id_, state_writes, pick_write, cursor_writes);
}

void ImGuiUiBackend::scene_pre_render_ex(
    const std::vector<UiStateWrite>& state_writes,
    const std::vector<UiPickWrite>& pick_writes,
    const std::vector<UiHoverWrite>& hover_writes,
    const std::vector<UiCursorWrite>& cursor_writes) {
    if (!scene_open_ || !scene_provider_)
        return;
    scene_provider_->pre_render_writes_ex(panel_id_, state_writes, pick_writes, hover_writes, cursor_writes);
}

UiSceneInput ImGuiUiBackend::scene_finish() {
    if (!scene_open_)
        return last_scene_input_;
    if (active_surface_kind_ == ActiveSurfaceKind::Scene && vector_surface_.active()) {
        canvas_saved_hit_ = vector_surface_.finish();
        active_surface_kind_ = ActiveSurfaceKind::None;
        restore_window_clip_rect();
    }
    scene_open_ = false;
    if (scene_delegated_) {
        scene_delegated_ = false;
        return last_scene_input_;
    }
    caliper_host::UiCheckpoint::set_active_scene(false);

    ImDrawList* dl = scene_draw_list_;
    scene_draw_list_ = nullptr;
    if (dl && scene_splitter_active_) {
        scene_splitter_.SetCurrentChannel(dl, 0);
        if (scene_provider_) {
            last_scene_input_ = scene_provider_->finish_viewport(dl);
        } else {
            const ImVec2 p0(scene_rect_.x, scene_rect_.y);
            const ImVec2 p1(scene_rect_.x + scene_rect_.w, scene_rect_.y + scene_rect_.h);
            const ImU32 deep = look_.deep ? look_.deep : sternbild::col::deep;
            const ImU32 rule = look_.rule_faint ? look_.rule_faint : sternbild::col::rule_faint;
            dl->AddRectFilled(p0, p1, deep);
            // Dear ImGui 1.92.8+ AddRect signature: (p_min, p_max, col, rounding, thickness, flags).
            dl->AddRect(p0, p1, rule, 0.0f, 1.0f, ImDrawFlags_None);
        }
        scene_splitter_.Merge(dl);
        scene_splitter_active_ = false;
        dl->PopClipRect();
        restore_window_clip_rect();
    } else if (scene_provider_) {
        last_scene_input_ = scene_provider_->finish_viewport(nullptr);
    }
    if (scene_provider_ && image_pool_)
        image_pool_->retain_source_texture(scene_provider_->take_viewport_texture_lease());
    return last_scene_input_;
}

void ImGuiUiBackend::scene_abort() {
    if (!scene_open_)
        return;
    if (active_surface_kind_ == ActiveSurfaceKind::Scene && vector_surface_.active()) {
        vector_surface_.unwind();
        active_surface_kind_ = ActiveSurfaceKind::None;
        restore_window_clip_rect();
    }
    canvas_saved_hit_.clear();
    canvas_vector_finished_ = false;
    scene_open_ = false;
    if (scene_delegated_) {
        scene_delegated_ = false;
        return;
    }
    caliper_host::UiCheckpoint::set_active_scene(false);

    ImDrawList* dl = scene_draw_list_;
    scene_draw_list_ = nullptr;
    if (dl && scene_splitter_active_) {
        scene_splitter_.Merge(dl);
        scene_splitter_active_ = false;
        dl->PopClipRect();
        restore_window_clip_rect();
    }
    if (scene_provider_)
        scene_provider_->abort_viewport();
}

// ---- Theme tokens & colormaps ----------------------------------------------

UiThemeTokens ImGuiUiBackend::theme_tokens() const {
    UiThemeTokens tok;
    const float scale = (look_.text_scale > 0.0f) ? look_.text_scale : 1.0f;

    tok.ground = look_.ground ? look_.ground : sternbild::col::ground;
    tok.deep = look_.deep ? look_.deep : sternbild::col::deep;
    tok.plate = look_.plate ? look_.plate : sternbild::col::plate;
    tok.plate_hover = look_.plate_hover ? look_.plate_hover : sternbild::col::plate_hover;
    tok.rule = look_.rule ? look_.rule : sternbild::col::rule;
    tok.rule_faint = look_.rule_faint ? look_.rule_faint : sternbild::col::rule_faint;
    tok.text = look_.text ? look_.text : sternbild::col::parchment;
    tok.secondary = look_.secondary ? look_.secondary : sternbild::col::secondary;
    tok.faint = look_.faint ? look_.faint : sternbild::col::faint;
    tok.accent = look_.accent ? look_.accent : sternbild::col::bronze;
    tok.focus = sternbild::col::focus;
    tok.line = look_.line ? look_.line : sternbild::col::parchment;
    tok.flat_point = look_.flat_point ? look_.flat_point : sternbild::col::flat_point;
    tok.warning = sternbild::col::warning;
    tok.status_error = sternbild::col::status_error;
    tok.error_text = sternbild::col::error_text;
    tok.status_run = sternbild::col::status_run;
    tok.status_wait = sternbild::col::status_wait;

    tok.ui_size = look_.ui_size > 0.0f ? look_.ui_size : sternbild::font_size::ui;
    tok.small_size = look_.small_size > 0.0f ? look_.small_size : sternbild::font_size::ui_small;
    tok.mono_size = look_.mono_size > 0.0f ? look_.mono_size : sternbild::font_size::mono;
    tok.text_scale = scale;
    tok.row_height = sternbild::metric::row * scale;
    tok.pad = sternbild::metric::pad * scale;
    tok.gap = sternbild::metric::gap * scale;
    tok.space_1 = sternbild::tokens::space::s1 * scale;
    tok.space_2 = sternbild::tokens::space::s2 * scale;
    tok.space_3 = sternbild::tokens::space::s3 * scale;
    tok.rule_width = sternbild::tokens::rule::width;
    return tok;
}

std::uint32_t ImGuiUiBackend::theme_series_color(std::size_t index_1based) const {
    static constexpr std::uint32_t kHouse[5] = {
        sternbild::col::vehicle,
        sternbild::col::dog,
        sternbild::col::bird,
        sternbild::col::cat,
        sternbild::col::other,
    };
    static constexpr std::uint32_t kPalette[16] = CALIPER_SCENE_PALETTE_INIT;
    const std::size_t idx = index_1based > 0 ? (index_1based - 1) : 0;
    return idx < 5 ? kHouse[idx] : kPalette[(idx - 5) % 16];
}

bool ImGuiUiBackend::theme_colormap(
    std::string_view name,
    double t,
    std::uint32_t* out_rgba) const {
    return evaluate_ui_colormap(name, t, out_rgba);
}

}  // namespace caliper_ui
