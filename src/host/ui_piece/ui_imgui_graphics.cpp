#include "ui_piece/ui_imgui_internal.h"

#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/ui_recovery.h"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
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
    plot_tool_active_ = false;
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

bool ImGuiUiBackend::plot_hovered() {
    return plot_style_active_ && ImPlot::IsPlotHovered();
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

std::pair<double, double> ImGuiUiBackend::pixels_to_plot(float px, float py) {
    if (!plot_style_active_)
        return {0.0, 0.0};
    const ImPlotPoint pt = ImPlot::PixelsToPlot(px, py);
    return {pt.x, pt.y};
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
    ImFont* raw_font = mono ? look_.mono_font : look_.ui_font;
    ImFont* font = raw_font ? raw_font : ImGui::GetFont();
    const float raw_size = mono ? look_.mono_size : look_.ui_size;
    const float font_size = raw_size > 0.0f ? raw_size : ImGui::GetFontSize();

    ImPlot::PushPlotClipRect();
    dl->AddText(
        font,
        font_size,
        ImVec2(x, y),
        static_cast<ImU32>(color),
        text.data(),
        text.data() + text.size());
    ImPlot::PopPlotClipRect();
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
    plot_tool_active_ = false;
    active_plot_title_.clear();
}

// ---- Clipped 2-D canvas ----------------------------------------------------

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

    canvas_clip_min_ = ImVec2(std::max(rmin.x, panel_min_.x), std::max(rmin.y, panel_min_.y));
    canvas_clip_max_ = ImVec2(std::min(rmax.x, panel_max_.x), std::min(rmax.y, panel_max_.y));
    has_canvas_ = true;

    record_rect_item("canvas", id_str, rmin, rmax);
    return UiCanvasRect{rmin.x, rmin.y, rmax.x - rmin.x, rmax.y - rmin.y};
}

UiCanvasInput ImGuiUiBackend::canvas_input() const {
    return last_canvas_input_;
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
    const ImVec2 p_min(std::min(x, x + w), std::min(y, y + h));
    const ImVec2 p_max(std::max(x, x + w), std::max(y, y + h));
    if (p_max.x <= p_min.x || p_max.y <= p_min.y)
        return;
    ImDrawList* dl = acquire_canvas_draw_list(has_canvas_, canvas_clip_min_, canvas_clip_max_);
    if (!dl)
        return;
    draw_rgba_image(dl, canvas_clip_min_, canvas_clip_max_, p_min, p_max, img_w, img_h, rgba_pixels, border);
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

    if (scene_provider_) {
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
    caliper_host::UiCheckpoint::set_active_scene(true, &ImGuiUiBackend::abort_from_checkpoint, this);
    return true;
}

void ImGuiUiBackend::scene_points(std::string_view id, const UiScenePoints& pts) {
    if (!scene_open_ || !scene_provider_)
        return;
    scene_provider_->stage_points(id, pts);
}

void ImGuiUiBackend::scene_lines(std::string_view id, const UiSceneLines& lines) {
    if (!scene_open_ || !scene_provider_)
        return;
    scene_provider_->stage_lines(id, lines);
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
    ImFont* raw_font = mono ? look_.mono_font : look_.ui_font;
    ImFont* font = raw_font ? raw_font : ImGui::GetFont();
    const float raw_size = mono ? look_.mono_size : look_.ui_size;
    const float font_size = raw_size > 0.0f ? raw_size : ImGui::GetFontSize();
    scene_draw_list_->AddText(
        font,
        font_size,
        ImVec2(scene_rect_min_.x + x, scene_rect_min_.y + y),
        static_cast<ImU32>(color),
        text.data(),
        text.data() + text.size());
}

void ImGuiUiBackend::scene_pre_render(
    const std::vector<UiStateWrite>& state_writes,
    const std::optional<UiPickWrite>& pick_write,
    const std::vector<UiCursorWrite>& cursor_writes) {
    if (!scene_open_ || !scene_provider_)
        return;
    scene_provider_->pre_render_writes(panel_id_, state_writes, pick_write, cursor_writes);
}

UiSceneInput ImGuiUiBackend::scene_finish() {
    if (!scene_open_)
        return last_scene_input_;
    scene_open_ = false;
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
    } else if (scene_provider_) {
        last_scene_input_ = scene_provider_->finish_viewport(nullptr);
    }
    return last_scene_input_;
}

void ImGuiUiBackend::scene_abort() {
    if (!scene_open_)
        return;
    scene_open_ = false;
    caliper_host::UiCheckpoint::set_active_scene(false);

    ImDrawList* dl = scene_draw_list_;
    scene_draw_list_ = nullptr;
    if (dl && scene_splitter_active_) {
        scene_splitter_.Merge(dl);
        scene_splitter_active_ = false;
        dl->PopClipRect();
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
