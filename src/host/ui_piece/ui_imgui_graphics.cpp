#include "ui_piece/ui_imgui_internal.h"

#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace caliper_ui {
namespace {

void pop_plot_style(bool& plot_pushed_font) {
    if (plot_pushed_font) {
        ImGui::PopFont();
        plot_pushed_font = false;
    }
    ImPlot::PopStyleVar(5);
    ImPlot::PopStyleColor(10);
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

}  // namespace

// ---- ImPlot series & queries -----------------------------------------------

bool ImGuiUiBackend::plot_begin(std::string_view title, const UiPlotOptions& opts) {
    before_item();

    const std::string title_str(title);
    const ImU32 ground = look_.ground ? look_.ground : sternbild::col::ground;
    const ImU32 rule_faint = look_.rule_faint ? look_.rule_faint : sternbild::col::rule_faint;
    const ImU32 secondary = look_.secondary ? look_.secondary : sternbild::col::secondary;
    const ImU32 faint = look_.faint ? look_.faint : sternbild::col::faint;

    ImPlot::PushStyleColor(ImPlotCol_FrameBg, IM_COL32_BLACK_TRANS);
    ImPlot::PushStyleColor(ImPlotCol_PlotBg, sternbild::col::deep);
    ImPlot::PushStyleColor(ImPlotCol_PlotBorder, sternbild::col::rule);
    ImPlot::PushStyleColor(ImPlotCol_LegendBg, sternbild::with_alpha(ground, 230));
    ImPlot::PushStyleColor(ImPlotCol_LegendBorder, sternbild::col::rule);
    ImPlot::PushStyleColor(ImPlotCol_LegendText, secondary);
    ImPlot::PushStyleColor(ImPlotCol_InlayText, secondary);
    ImPlot::PushStyleColor(ImPlotCol_AxisText, faint);
    ImPlot::PushStyleColor(ImPlotCol_AxisGrid, rule_faint);
    ImPlot::PushStyleColor(ImPlotCol_AxisTick, sternbild::col::rule);
    ImPlot::PushStyleVar(ImPlotStyleVar_PlotPadding, ImVec2(4.0f, 6.0f));
    ImPlot::PushStyleVar(ImPlotStyleVar_LabelPadding, ImVec2(5.0f, 4.0f));
    ImPlot::PushStyleVar(ImPlotStyleVar_MajorTickLen, ImVec2(4.0f, 4.0f));
    ImPlot::PushStyleVar(ImPlotStyleVar_MinorTickLen, ImVec2(2.0f, 2.0f));
    ImPlot::PushStyleVar(ImPlotStyleVar_FitPadding, ImVec2(0.0f, 0.05f));

    plot_pushed_font_ = (look_.mono_font != nullptr);
    if (plot_pushed_font_)
        ImGui::PushFont(look_.mono_font, std::max(10.0f, look_.mono_size - 1.0f));

    const float w = (opts.width == 0.0f) ? -1.0f : opts.width;
    const float h = (opts.height <= 0.0f) ? 180.0f : opts.height;
    ImPlotFlags flags = ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect;
    if (opts.legend.has_value() && !*opts.legend)
        flags |= ImPlotFlags_NoLegend;

    const bool opened = ImPlot::BeginPlot(title_str.c_str(), ImVec2(w, h), flags);
    if (!opened) {
        pop_plot_style(plot_pushed_font_);
        return false;
    }

    const char* x_lbl = opts.x_label.empty() ? nullptr : opts.x_label.c_str();
    const char* y_lbl = opts.y_label.empty() ? nullptr : opts.y_label.c_str();
    const ImPlotAxisFlags x_flags =
        (opts.x_min.has_value() && opts.x_max.has_value()) ? ImPlotAxisFlags_None : ImPlotAxisFlags_AutoFit;
    const ImPlotAxisFlags y_flags =
        (opts.y_min.has_value() && opts.y_max.has_value()) ? ImPlotAxisFlags_None : ImPlotAxisFlags_AutoFit;
    ImPlot::SetupAxes(x_lbl, y_lbl, x_flags, y_flags);

    if (opts.x_log)
        ImPlot::SetupAxisScale(ImAxis_X1, ImPlotScale_Log10);
    if (opts.y_log)
        ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
    if (opts.x_min.has_value() && opts.x_max.has_value())
        ImPlot::SetupAxisLimits(ImAxis_X1, *opts.x_min, *opts.x_max, ImPlotCond_Always);
    if (opts.y_min.has_value() && opts.y_max.has_value())
        ImPlot::SetupAxisLimits(ImAxis_Y1, *opts.y_min, *opts.y_max, ImPlotCond_Always);

    active_plot_title_ = title_str;
    plot_style_active_ = true;
    return true;
}

void ImGuiUiBackend::plot_line(
    std::string_view label,
    const double* xs,
    const double* ys,
    std::size_t count) {
    if (!plot_style_active_ || count == 0 || !xs || !ys)
        return;
    const std::string label_str(label);
    ImPlot::PlotLine(label_str.c_str(), xs, ys, static_cast<int>(count));
}

void ImGuiUiBackend::plot_line_ex(
    std::string_view label,
    const double* xs,
    const double* ys,
    std::size_t count,
    const UiPlotSpec& style) {
    if (!plot_style_active_ || count == 0 || !xs || !ys)
        return;
    const std::string label_str(label);
    const ImPlotSpec im = make_implot_style(style);
    ImPlot::PlotLine(label_str.c_str(), xs, ys, static_cast<int>(count), im);
}

void ImGuiUiBackend::plot_scatter(
    std::string_view label,
    const double* xs,
    const double* ys,
    std::size_t count,
    const UiPlotSpec& style) {
    if (!plot_style_active_ || count == 0 || !xs || !ys)
        return;
    const std::string label_str(label);
    ImPlotSpec im = make_implot_style(style);
    if (style.marker.empty())
        im.Marker = ImPlotMarker_Circle;
    if (style.fill_color.has_value())
        im.MarkerFillColor = ImGui::ColorConvertU32ToFloat4(static_cast<ImU32>(*style.fill_color));
    ImPlot::PlotScatter(label_str.c_str(), xs, ys, static_cast<int>(count), im);
}

void ImGuiUiBackend::plot_bars(
    std::string_view label,
    const double* xs,
    const double* ys,
    std::size_t count,
    const UiPlotSpec& style) {
    if (!plot_style_active_ || count == 0 || !xs || !ys)
        return;
    const std::string label_str(label);
    ImPlotSpec im = make_implot_style(style);
    if (!style.fill_color.has_value() && style.color.has_value())
        im.FillColor = ImGui::ColorConvertU32ToFloat4(static_cast<ImU32>(*style.color));
    if (style.horizontal)
        im.Flags |= ImPlotBarsFlags_Horizontal;
    ImPlot::PlotBars(label_str.c_str(), xs, ys, static_cast<int>(count), style.bar_size, im);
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
    const std::string label_str(label);
    ImPlotSpec im = make_implot_style(style);
    if (horizontal)
        im.Flags |= ImPlotInfLinesFlags_Horizontal;
    ImPlot::PlotInfLines(label_str.c_str(), coords, static_cast<int>(count), im);
}

bool ImGuiUiBackend::plot_hovered() {
    return plot_style_active_ && ImPlot::IsPlotHovered();
}

std::pair<double, double> ImGuiUiBackend::plot_mouse_pos() {
    if (!plot_style_active_)
        return {0.0, 0.0};
    const ImPlotPoint p = ImPlot::GetPlotMousePos();
    return {p.x, p.y};
}

void ImGuiUiBackend::plot_finish() {
    if (!plot_style_active_)
        return;
    const ImVec2 plot_pos = ImPlot::GetPlotPos();
    const ImVec2 plot_size = ImPlot::GetPlotSize();
    ImPlot::EndPlot();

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

    pop_plot_style(plot_pushed_font_);
    plot_style_active_ = false;
    active_plot_title_.clear();
}

// ---- Clipped 2-D canvas ----------------------------------------------------

UiCanvasRect ImGuiUiBackend::canvas_reserve(std::string_view id, float w, float h) {
    before_item();

    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float eff_w = std::max(1.0f, w <= 0.0f ? avail.x : w);
    const float eff_h = std::max(1.0f, h <= 0.0f ? avail.y : h);
    const std::string id_str = id.empty() ? std::string("##canvas") : std::string(id);

    ImGui::InvisibleButton(id_str.c_str(), ImVec2(eff_w, eff_h));
    const ImVec2 rmin = ImGui::GetItemRectMin();
    const ImVec2 rmax = ImGui::GetItemRectMax();

    canvas_clip_min_ = ImVec2(std::max(rmin.x, panel_min_.x), std::max(rmin.y, panel_min_.y));
    canvas_clip_max_ = ImVec2(std::min(rmax.x, panel_max_.x), std::min(rmax.y, panel_max_.y));
    has_canvas_ = true;

    record_rect_item("canvas", id_str, rmin, rmax);
    return UiCanvasRect{rmin.x, rmin.y, rmax.x - rmin.x, rmax.y - rmin.y};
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

    dl->PushClipRect(canvas_clip_min_, canvas_clip_max_, true);
    dl->AddText(
        font,
        font_size,
        ImVec2(x, y),
        static_cast<ImU32>(color),
        text.data(),
        text.data() + text.size());
    dl->PopClipRect();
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
    return tok;
}

bool ImGuiUiBackend::theme_colormap(
    std::string_view name,
    double t,
    std::uint32_t* out_rgba) const {
    return evaluate_ui_colormap(name, t, out_rgba);
}

}  // namespace caliper_ui
