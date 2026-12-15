#include "ui_piece/ui_imgui_internal.h"

#include "pages/view_loading.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace caliper_ui {
namespace {

constexpr int kTableStyleColorCount = 5;

ImU32 look_color(ImU32 v, ImU32 fallback) {
    return v != 0 ? v : fallback;
}

bool has_custom_accent(ImU32 accent) {
    return accent != 0 && accent != sternbild::col::bronze;
}

ImU32 selection_mark(ImU32 accent) {
    return has_custom_accent(accent) ? accent : sternbild::accent().mark;
}

std::string truncate_utf8(std::string_view s, std::size_t max_bytes) {
    if (s.size() <= max_bytes)
        return std::string(s);
    std::size_t end = max_bytes;
    if (end > 0 && (static_cast<unsigned char>(s[end]) & 0xC0u) == 0x80u) {
        while (end > 0 && (static_cast<unsigned char>(s[end - 1]) & 0xC0u) == 0x80u)
            --end;
        if (end > 0)
            --end;
    }
    return std::string(s.substr(0, end));
}

std::string truncate_text_to_width(
    ImFont* font,
    float size,
    std::string_view text,
    float max_w,
    bool* truncated_out) {
    if (truncated_out)
        *truncated_out = false;
    if (text.empty() || max_w <= 1.0f) {
        if (truncated_out && !text.empty())
            *truncated_out = true;
        return {};
    }
    auto measure = [&](std::string_view sv) -> float {
        if (sv.empty())
            return 0.0f;
        if (font)
            return font->CalcTextSizeA(size, FLT_MAX, 0.0f, sv.data(), sv.data() + sv.size()).x;
        return ImGui::CalcTextSize(sv.data(), sv.data() + sv.size()).x;
    };
    if (measure(text) <= max_w + 0.25f)
        return std::string(text);

    if (truncated_out)
        *truncated_out = true;
    constexpr std::string_view kEllipsis = "...";
    if (measure(kEllipsis) > max_w + 0.25f)
        return {};

    std::vector<std::size_t> cuts;
    cuts.reserve(text.size());
    for (std::size_t i = 1; i < text.size(); ++i) {
        if ((static_cast<unsigned char>(text[i]) & 0xC0u) != 0x80u && text[i - 1] != ' ')
            cuts.push_back(i);
    }

    std::size_t lo = 0;
    std::size_t hi = cuts.size();
    while (lo < hi) {
        const std::size_t mid = (lo + hi + 1) / 2;
        std::string cand(text.substr(0, cuts[mid - 1]));
        cand += kEllipsis;
        if (measure(cand) <= max_w + 0.25f) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if (lo == 0)
        return std::string(kEllipsis);
    std::string out(text.substr(0, cuts[lo - 1]));
    out += kEllipsis;
    return out;
}

double range_value_to_norm(double v, double lo, double hi, bool logarithmic) {
    if (hi <= lo)
        return 0.0;
    const double c = std::clamp(v, lo, hi);
    if (logarithmic && lo > 0.0 && hi > lo) {
        const double llo = std::log(lo);
        const double lhi = std::log(hi);
        if (lhi > llo)
            return std::clamp((std::log(c) - llo) / (lhi - llo), 0.0, 1.0);
    }
    return std::clamp((c - lo) / (hi - lo), 0.0, 1.0);
}

double range_norm_to_value(double t, double lo, double hi, bool logarithmic) {
    if (hi <= lo)
        return lo;
    const double u = std::clamp(t, 0.0, 1.0);
    if (logarithmic && lo > 0.0 && hi > lo) {
        const double llo = std::log(lo);
        const double lhi = std::log(hi);
        return std::clamp(std::exp(llo + u * (lhi - llo)), lo, hi);
    }
    return std::clamp(lo + u * (hi - lo), lo, hi);
}

bool slider_will_open_temp_input(ImGuiID track_id, ImVec2 track_min, ImVec2 track_max) {
    if (ImGui::TempInputIsActive(track_id))
        return true;
    ImGuiContext* g = ImGui::GetCurrentContext();
    ImGuiWindow* win = ImGui::GetCurrentWindow();
    if (!g || !win || win->SkipItems)
        return false;
    if ((g->CurrentItemFlags & ImGuiItemFlags_Disabled) != 0)
        return false;
    if (g->NavActivateId == track_id && (g->NavActivateFlags & ImGuiActivateFlags_PreferInput) != 0)
        return true;
    if (g->IO.KeyCtrl &&
        g->HoveredWindow == win &&
        (g->ActiveId == 0 || g->ActiveId == track_id) &&
        ImGui::IsMouseHoveringRect(track_min, track_max) &&
        ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        return true;
    }
    return false;
}

}  // namespace

// ---- Layout helpers ---------------------------------------------------------

void ImGuiUiBackend::row_begin() {
    before_item();
    ImGui::BeginGroup();
    flow_stack_.push_back(FlowScope{true, 0});
}

void ImGuiUiBackend::row_end() {
    clear_last_field_item();
    if (!flow_stack_.empty())
        flow_stack_.pop_back();
    ImGui::EndGroup();
}

void ImGuiUiBackend::same_line(float offset, float spacing) {
    ImGui::SameLine(offset, spacing);
    manual_same_line_pending_ = true;
}

void ImGuiUiBackend::column_begin() {
    before_item();
    ImGui::BeginGroup();
    flow_stack_.push_back(FlowScope{false, 0});
}

void ImGuiUiBackend::column_end() {
    clear_last_field_item();
    if (!flow_stack_.empty())
        flow_stack_.pop_back();
    ImGui::EndGroup();
}

void ImGuiUiBackend::group_begin() {
    before_item();
    ImGui::BeginGroup();
    flow_stack_.push_back(FlowScope{false, 0});
}

void ImGuiUiBackend::group_end() {
    clear_last_field_item();
    if (!flow_stack_.empty())
        flow_stack_.pop_back();
    ImGui::EndGroup();
}

ImGuiUiBackend::FieldRowMetrics ImGuiUiBackend::compute_field_row_metrics(float total_w, bool has_value) const {
    FieldRowMetrics m;
    m.total_w = std::max(1.0f, total_w);
    m.has_value = has_value;
    const float s = (look_.text_scale > 0.0f && std::isfinite(look_.text_scale)) ? look_.text_scale : 1.0f;
    const float base_gap = std::floor(std::max(4.0f, 8.0f * s));
    const float ref_label_w = std::floor(std::clamp(m.total_w * 0.28f, 72.0f * s, 160.0f * s));
    const float ref_value_w = std::floor(std::clamp(m.total_w * 0.22f, 76.0f * s, 116.0f * s));

    // Share the 3-column shrink threshold across sliders and field_row so stacked tracks
    // align on the same left edge even below 212 * text_scale.
    const float ref_gaps = 2.0f * base_gap;
    const float min_ctrl = std::floor(48.0f * s);
    m.label_w = ref_label_w;
    m.value_w = has_value ? ref_value_w : 0.0f;
    if (ref_label_w + ref_value_w + ref_gaps + min_ctrl > m.total_w) {
        const float budget = std::max(0.0f, m.total_w - ref_gaps - min_ctrl);
        const float sum = ref_label_w + ref_value_w;
        if (sum > 0.0f) {
            const float ratio = budget / sum;
            m.label_w = std::floor(ref_label_w * ratio);
            m.value_w = has_value ? std::floor(ref_value_w * ratio) : 0.0f;
        }
    }

    m.label_gap = (m.label_w > 0.0f) ? base_gap : 0.0f;
    m.value_gap = (has_value && m.value_w > 0.0f) ? base_gap : 0.0f;
    const float used_gaps = m.label_gap + m.value_gap;
    m.control_w = std::max(1.0f, m.total_w - m.label_w - m.value_w - used_gaps);
    return m;
}

float ImGuiUiBackend::consume_field_row_width() const {
    const float avail_w = !field_row_stack_.empty()
        ? field_row_stack_.back().metrics.control_w
        : std::max(1.0f, ImGui::GetContentRegionAvail().x);
    if (ImGuiContext* g = ImGui::GetCurrentContext()) {
        if ((g->NextItemData.HasFlags & ImGuiNextItemDataFlags_HasWidth) != 0) {
            const float next_w = g->NextItemData.Width;
            g->NextItemData.HasFlags &= ~ImGuiNextItemDataFlags_HasWidth;
            if (next_w > 0.0f)
                return next_w;
            if (next_w < 0.0f)
                return std::max(1.0f, avail_w + next_w);
        }
    }
    return avail_w;
}

void ImGuiUiBackend::draw_field_label_column(
    ImVec2 origin,
    float label_w,
    float row_h,
    std::string_view vis_label) {
    ImGui::SetCursorScreenPos(origin);
    ImGui::Dummy(ImVec2(std::max(0.0f, label_w), row_h));
    if (vis_label.empty() || label_w <= 1.0f)
        return;

    ImFont* font = look_.ui_font ? look_.ui_font : ImGui::GetFont();
    const float font_size = look_.ui_size > 0.0f ? look_.ui_size : ImGui::GetFontSize();
    const ImU32 secondary = look_color(look_.secondary, sternbild::col::secondary);

    bool truncated = false;
    const std::string shown = truncate_text_to_width(font, font_size, vis_label, label_w, &truncated);
    if (!shown.empty()) {
        if (ImDrawList* dl = ImGui::GetWindowDrawList()) {
            const ImVec2 sz = font
                ? font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, shown.data(), shown.data() + shown.size())
                : ImGui::CalcTextSize(shown.data(), shown.data() + shown.size());
            const float ty = origin.y + std::floor((row_h - sz.y) * 0.5f);
            dl->AddText(font, font_size, ImVec2(origin.x, ty), secondary, shown.data(), shown.data() + shown.size());
            if (ImGuiWindow* win = ImGui::GetCurrentWindow(); win && !win->SkipItems) {
                const int region_id = window_region_stack_.empty() ? 0 : window_region_stack_.back();
                const bool check_vert = (scroll_depth_ == 0 && table_scroll_depth_ == 0);
                record_text_item(
                    shown,
                    origin.x,
                    ty,
                    origin.x + sz.x,
                    ty + sz.y,
                    dl->GetClipRectMin(),
                    dl->GetClipRectMax(),
                    region_id,
                    check_vert,
                    false);
            }
        }
    }
    if (truncated && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("%.*s", static_cast<int>(vis_label.size()), vis_label.data());
    }
}

void ImGuiUiBackend::draw_field_value_column(
    ImVec2 origin,
    float value_w,
    float row_h,
    std::string_view value_text) {
    ImGui::SetCursorScreenPos(origin);
    ImGui::Dummy(ImVec2(std::max(0.0f, value_w), row_h));
    if (value_text.empty() || value_w <= 1.0f)
        return;

    ImFont* font = look_.mono_font ? look_.mono_font : ImGui::GetFont();
    const float font_size = look_.mono_size > 0.0f ? look_.mono_size : ImGui::GetFontSize();
    const ImU32 text_col = look_color(look_.text, sternbild::col::parchment);

    bool truncated = false;
    const std::string shown = truncate_text_to_width(font, font_size, value_text, value_w, &truncated);
    if (!shown.empty()) {
        if (ImDrawList* dl = ImGui::GetWindowDrawList()) {
            const ImVec2 sz = font
                ? font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, shown.data(), shown.data() + shown.size())
                : ImGui::CalcTextSize(shown.data(), shown.data() + shown.size());
            const float tx = origin.x + std::max(0.0f, std::floor(value_w - sz.x));
            const float ty = origin.y + std::floor((row_h - sz.y) * 0.5f);
            dl->AddText(font, font_size, ImVec2(tx, ty), text_col, shown.data(), shown.data() + shown.size());
            if (ImGuiWindow* win = ImGui::GetCurrentWindow(); win && !win->SkipItems) {
                const int region_id = window_region_stack_.empty() ? 0 : window_region_stack_.back();
                const bool check_vert = (scroll_depth_ == 0 && table_scroll_depth_ == 0);
                record_text_item(
                    shown,
                    tx,
                    ty,
                    tx + sz.x,
                    ty + sz.y,
                    dl->GetClipRectMin(),
                    dl->GetClipRectMax(),
                    region_id,
                    check_vert,
                    false);
            }
        }
    }
    if (truncated && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("%.*s", static_cast<int>(value_text.size()), value_text.data());
    }
}

void ImGuiUiBackend::field_row_begin(std::string_view label, std::optional<std::string_view> value_text) {
    before_item();
    const bool has_value = value_text.has_value();
    const float total_w = consume_field_row_width();
    const FieldRowMetrics m = compute_field_row_metrics(total_w, has_value);
    const ImVec2 origin = ImFloor(ImGui::GetCursorScreenPos());
    const float row_h = ImGui::GetFrameHeight();

    const std::string label_str(label);
    const char* raw = label_str.c_str();
    const char* label_end = ImGui::FindRenderedTextEnd(raw);
    const std::string_view vis_label(raw, static_cast<std::size_t>(label_end - raw));

    ImGui::PushID(label_str.empty() ? "##field_row" : raw);
    ImGui::BeginGroup();
    if (m.label_w > 0.0f)
        draw_field_label_column(origin, m.label_w, row_h, vis_label);

    const float ctrl_x = origin.x + m.label_w + m.label_gap;
    ImGui::SetCursorScreenPos(ImVec2(ctrl_x, origin.y));
    ImGui::BeginGroup();
    ImGui::PushItemWidth(m.control_w);

    FieldRowState st;
    st.label = label_str;
    if (has_value)
        st.value_text.assign(value_text->data(), value_text->size());
    st.origin = origin;
    st.row_h = row_h;
    st.metrics = m;
    field_row_stack_.push_back(std::move(st));
    flow_stack_.push_back(FlowScope{false, 0});
}

void ImGuiUiBackend::field_row_end() {
    clear_last_field_item();
    finish_open_canvas_for_imgui();
    if (field_row_stack_.empty())
        return;

    const FieldRowState st = std::move(field_row_stack_.back());
    field_row_stack_.pop_back();
    if (!flow_stack_.empty())
        flow_stack_.pop_back();

    ImGui::PopItemWidth();
    if (ImGuiWindow* win = ImGui::GetCurrentWindow(); win && win->DC.IsSetPos) {
        ImGui::Dummy(ImVec2(st.metrics.control_w, st.row_h));
    }
    ImGui::EndGroup();
    const ImVec2 ctrl_max = ImGui::GetItemRectMax();

    if (st.metrics.has_value && st.metrics.value_w > 0.0f) {
        const float val_x =
            st.origin.x + st.metrics.label_w + st.metrics.label_gap + st.metrics.control_w + st.metrics.value_gap;
        draw_field_value_column(ImVec2(val_x, st.origin.y), st.metrics.value_w, st.row_h, st.value_text);
    }

    ImGui::EndGroup();
    const float final_h = std::max(st.row_h, ctrl_max.y - st.origin.y);
    record_rect_item(
        "field_row",
        st.label,
        st.origin,
        ImVec2(st.origin.x + st.metrics.total_w, st.origin.y + final_h));
    ImGui::PopID();
}

void ImGuiUiBackend::separator() {
    before_item();
    ImGui::Separator();
}

void ImGuiUiBackend::spacing() {
    clear_last_field_item();
    ImGui::Spacing();
}

void ImGuiUiBackend::dummy(float w, float h) {
    before_item();
    ImGui::Dummy(ImVec2(std::max(0.0f, w), std::max(0.0f, h)));
}

void ImGuiUiBackend::indent_begin(float w) {
    if (w > 0.0f)
        ImGui::Indent(w);
}

void ImGuiUiBackend::indent_end(float w) {
    if (w > 0.0f)
        ImGui::Unindent(w);
}

void ImGuiUiBackend::disabled_begin(bool disabled) {
    finish_open_canvas_for_imgui();
    const bool tokens = disabled && control_chrome_;
    disabled_tokens_.push_back(tokens);
    if (tokens) {
        // The alpha must be 1 before BeginDisabled reads it, so that the tokens are not dimmed twice.
        ImGui::PushStyleVar(ImGuiStyleVar_DisabledAlpha, 1.0f);
        ImGui::PushStyleColor(ImGuiCol_Text, look_.faint ? look_.faint : sternbild::col::faint);
        ImGui::PushStyleColor(ImGuiCol_Border, look_.rule_faint ? look_.rule_faint : sternbild::col::rule_faint);
        ImGui::PushStyleColor(ImGuiCol_Button, 0);   // the chrome's disabled plate has no fill
        // A disabled slider or field has no fill either, and its grab is faint ink and not the accent.
        ImGui::PushStyleColor(ImGuiCol_FrameBg, 0);
        ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, 0);
        ImGui::PushStyleColor(ImGuiCol_FrameBgActive, 0);
        ImGui::PushStyleColor(ImGuiCol_SliderGrab, look_.faint ? look_.faint : sternbild::col::faint);
        ImGui::PushStyleColor(ImGuiCol_SliderGrabActive, look_.faint ? look_.faint : sternbild::col::faint);
    }
    ImGui::BeginDisabled(disabled);
}

void ImGuiUiBackend::disabled_end() {
    finish_open_canvas_for_imgui();
    ImGui::EndDisabled();
    if (!disabled_tokens_.empty()) {
        if (disabled_tokens_.back()) {
            ImGui::PopStyleColor(8);
            ImGui::PopStyleVar();
        }
        disabled_tokens_.pop_back();
    }
}

void ImGuiUiBackend::set_cursor_pos(float x, float y) {
    finish_open_canvas_for_imgui();
    ImGui::SetCursorScreenPos(ImVec2(panel_min_.x + x, panel_min_.y + y));
}

std::pair<float, float> ImGuiUiBackend::cursor_pos() {
    finish_open_canvas_for_imgui();
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    return {pos.x - panel_min_.x, pos.y - panel_min_.y};
}

void ImGuiUiBackend::set_next_width(float w) {
    finish_open_canvas_for_imgui();
    ImGui::SetNextItemWidth(w);
}

float ImGuiUiBackend::text_width(std::string_view text, bool mono) const {
    if (text.empty())
        return 0.0f;
    ImFont* font = mono ? look_.mono_font : look_.ui_font;
    const float size = mono
        ? (look_.mono_size > 0.0f ? look_.mono_size : ImGui::GetFontSize())
        : (look_.ui_size > 0.0f ? look_.ui_size : ImGui::GetFontSize());
    if (font)
        return font->CalcTextSizeA(size, FLT_MAX, 0.0f, text.data(), text.data() + text.size()).x;
    return ImGui::CalcTextSize(text.data(), text.data() + text.size()).x;
}

float ImGuiUiBackend::frame_height() const {
    return ImGui::GetFrameHeight();
}

float ImGuiUiBackend::text_line_height() const {
    return ImGui::GetTextLineHeight();
}

bool ImGuiUiBackend::item_hovered(bool allow_disabled) const {
    const ImGuiHoveredFlags flags =
        allow_disabled ? ImGuiHoveredFlags_AllowWhenDisabled : ImGuiHoveredFlags_None;
    if (last_field_item_.valid) {
        const bool track_hov = allow_disabled
            ? last_field_item_.hovered_allow_disabled
            : last_field_item_.hovered;
        return track_hov || ImGui::IsItemHovered(flags);
    }
    return ImGui::IsItemHovered(flags);
}

bool ImGuiUiBackend::item_deactivated_after_edit() const {
    if (last_field_item_.valid)
        return last_field_item_.deactivated_after_edit;
    return ImGui::IsItemDeactivatedAfterEdit();
}

bool ImGuiUiBackend::scroll_begin(std::string_view id, float w, float h) {
    before_item();
    const std::string id_str = id.empty() ? std::string("##scroll") : std::string(id);
    body_capture.pause();
    const bool vis = ImGui::BeginChild(
        id_str.c_str(),
        ImVec2(w, h),
        ImGuiChildFlags_Borders,
        ImGuiWindowFlags_NoBackground);
    body_capture.resume();
    flow_stack_.push_back(FlowScope{false, 0});
    window_region_stack_.push_back(next_region_id_++);
    ++scroll_depth_;
    return vis;
}

void ImGuiUiBackend::scroll_end() {
    clear_last_field_item();
    finish_open_canvas_for_imgui();
    if (!flow_stack_.empty())
        flow_stack_.pop_back();
    if (window_region_stack_.size() > 1)
        window_region_stack_.pop_back();
    if (scroll_depth_ > 0)
        --scroll_depth_;
    body_capture.pause();
    ImGui::EndChild();
    body_capture.resume();
}

namespace {

void apply_area_child_z_order(std::vector<ImGuiUiBackend::AreaChildEntry>& entries) {
    if (entries.size() < 2)
        return;

    std::vector<ImGuiUiBackend::AreaChildEntry> unique;
    unique.reserve(entries.size());
    for (const auto& e : entries) {
        if (!e.window)
            continue;
        bool replaced = false;
        for (auto& u : unique) {
            if (u.window == e.window) {
                u = e;
                replaced = true;
                break;
            }
        }
        if (!replaced)
            unique.push_back(e);
    }
    if (unique.size() < 2)
        return;

    std::vector<short> slots;
    slots.reserve(unique.size());
    for (const auto& e : unique)
        slots.push_back(e.window->BeginOrderWithinParent);
    std::sort(slots.begin(), slots.end());

    std::stable_sort(
        unique.begin(),
        unique.end(),
        [](const ImGuiUiBackend::AreaChildEntry& a, const ImGuiUiBackend::AreaChildEntry& b) {
            if (a.order != b.order)
                return a.order < b.order;
            return a.seq < b.seq;
        });

    for (std::size_t i = 0; i < unique.size(); ++i)
        unique[i].window->BeginOrderWithinParent = slots[i];
}

}  // namespace

bool ImGuiUiBackend::area_begin(
    std::string_view id,
    float x,
    float y,
    float w,
    float h,
    const UiAreaOptions& opts) {
    finish_open_canvas_for_imgui();

    const float pw = std::max(1.0f, panel_max_.x - panel_min_.x);
    const float ph = std::max(1.0f, panel_max_.y - panel_min_.y);
    const float fx = std::clamp(x, 0.0f, 1.0f);
    const float fy = std::clamp(y, 0.0f, 1.0f);
    const float fw = std::clamp(w, 0.0f, 1.0f - fx);
    const float fh = std::clamp(h, 0.0f, 1.0f - fy);

    float ax0 = std::floor(panel_min_.x + fx * pw);
    float ay0 = std::floor(panel_min_.y + fy * ph);
    const float ax1 = std::floor(panel_min_.x + (fx + fw) * pw);
    const float ay1 = std::floor(panel_min_.y + (fy + fh) * ph);
    const float aw = std::max(1.0f, ax1 - ax0);
    const float ah = std::max(1.0f, ay1 - ay0);
    if (ax0 + aw > panel_max_.x)
        ax0 = std::max(panel_min_.x, panel_max_.x - aw);
    if (ay0 + ah > panel_max_.y)
        ay0 = std::max(panel_min_.y, panel_max_.y - ah);

    const ImVec2 area_min(ax0, ay0);
    const ImVec2 area_max(ax0 + aw, ay0 + ah);

    AreaScope scope;
    scope.parent_window = ImGui::GetCurrentWindow();
    if (scope.parent_window) {
        scope.saved_cursor_pos = scope.parent_window->DC.CursorPos;
        scope.saved_cursor_pos_prev_line = scope.parent_window->DC.CursorPosPrevLine;
        scope.saved_cursor_max_pos = scope.parent_window->DC.CursorMaxPos;
        scope.saved_ideal_max_pos = scope.parent_window->DC.IdealMaxPos;
        scope.saved_prev_line_size = scope.parent_window->DC.PrevLineSize;
        scope.saved_curr_line_size = scope.parent_window->DC.CurrLineSize;
        scope.saved_is_same_line = scope.parent_window->DC.IsSameLine;
        scope.saved_is_set_pos = scope.parent_window->DC.IsSetPos;
    }
    scope.saved_panel_min = panel_min_;
    scope.saved_panel_max = panel_max_;
    scope.saved_flow_stack = std::move(flow_stack_);
    flow_stack_.clear();
    scope.saved_manual_same_line_pending = manual_same_line_pending_;
    manual_same_line_pending_ = false;
    scope.area_min = area_min;
    scope.area_max = area_max;
    scope.order = opts.order;
    scope.seq = next_area_seq_++;
    scope.border = opts.border;
    scope.scroll = opts.scroll;

    const float pad = std::max(0.0f, opts.padding);
    const std::string id_label(id);
    const std::string child_id = id.empty() ? std::string("##area") : ("##area_" + id_label);

    ImGui::SetCursorScreenPos(area_min);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(pad, pad));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);

    const ImGuiChildFlags child_flags =
        pad > 0.0f ? ImGuiChildFlags_AlwaysUseWindowPadding : ImGuiChildFlags_None;
    ImGuiWindowFlags win_flags = ImGuiWindowFlags_NoBackground;
    if (!opts.scroll)
        win_flags |= ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse;
    if (!opts.interactive)
        win_flags |= ImGuiWindowFlags_NoInputs;

    body_capture.pause();
    const bool vis = ImGui::BeginChild(child_id.c_str(), ImVec2(aw, ah), child_flags, win_flags);
    body_capture.resume();
    ImGui::PopStyleVar(3);

    scope.child_window = ImGui::GetCurrentWindow();
    scope.visible = vis;
    if (vis && opts.bg.has_value()) {
        if (ImDrawList* dl = ImGui::GetWindowDrawList()) {
            dl->AddRectFilled(area_min, area_max, static_cast<ImU32>(*opts.bg));
        }
    }

    panel_min_ = area_min;
    panel_max_ = area_max;
    window_region_stack_.push_back(next_region_id_++);
    if (opts.scroll)
        ++scroll_depth_;

    record_rect_item("area", id_label.empty() ? child_id : id_label, area_min, area_max);
    const ImRect clipped = scope.child_window->ClipRect;
    auto stack_order = area_stack_.empty() ? decltype(UiAreaLinkRegion::stack_order){}
                                          : area_links[area_stack_.back().seq].stack_order;
    stack_order.emplace_back(scope.order, scope.seq);
    area_links.push_back({std::to_string(scope.child_window->ID),
        {clipped.Min.x, clipped.Min.y, clipped.Max.x, clipped.Max.y}, false,
        {}, std::string(id), std::move(stack_order)});
    area_stack_.push_back(std::move(scope));
    return vis;
}

void ImGuiUiBackend::area_link_write() {
    if (!area_stack_.empty()) area_links[area_stack_.back().seq].writes_links = true;
}

void ImGuiUiBackend::area_link_read(UiLinkReadKind kind, std::string_view id) {
    if (!area_stack_.empty()) area_links[area_stack_.back().seq].reads.emplace(kind, id);
}

void ImGuiUiBackend::area_end() {
    finish_open_canvas_for_imgui();
    if (area_stack_.empty())
        return;

    AreaScope scope = std::move(area_stack_.back());
    area_stack_.pop_back();

    if (scope.visible && scope.border) {
        if (ImDrawList* dl = ImGui::GetWindowDrawList()) {
            const ImU32 border_col = look_.rule ? look_.rule : sternbild::col::rule;
            dl->AddRect(scope.area_min, scope.area_max, border_col, 0.0f, ImDrawFlags_None, 1.0f);
        }
    }

    if (ImGuiWindow* win = ImGui::GetCurrentWindow(); win && win->DC.IsSetPos) {
        ImGui::SetCursorScreenPos(scope.area_min);
        ImGui::Dummy(ImVec2(0.0f, 0.0f));
    }

    body_capture.pause();
    ImGui::EndChild();
    body_capture.resume();

    if (ImGuiWindow* parent = ImGui::GetCurrentWindow(); parent && parent == scope.parent_window) {
        parent->DC.CursorPos = scope.saved_cursor_pos;
        parent->DC.CursorPosPrevLine = scope.saved_cursor_pos_prev_line;
        parent->DC.CursorMaxPos = scope.saved_cursor_max_pos;
        parent->DC.IdealMaxPos = scope.saved_ideal_max_pos;
        parent->DC.PrevLineSize = scope.saved_prev_line_size;
        parent->DC.CurrLineSize = scope.saved_curr_line_size;
        parent->DC.IsSameLine = scope.saved_is_same_line;
        parent->DC.IsSetPos = scope.saved_is_set_pos;
    }

    panel_min_ = scope.saved_panel_min;
    panel_max_ = scope.saved_panel_max;
    flow_stack_ = std::move(scope.saved_flow_stack);
    manual_same_line_pending_ = scope.saved_manual_same_line_pending;
    if (window_region_stack_.size() > 1)
        window_region_stack_.pop_back();
    if (scope.scroll && scroll_depth_ > 0)
        --scroll_depth_;

    if (scope.parent_window && scope.child_window) {
        const AreaChildEntry entry{scope.child_window, scope.order, scope.seq};
        bool appended = false;
        for (auto& bucket : area_children_by_parent_) {
            if (bucket.first == scope.parent_window) {
                bucket.second.push_back(entry);
                appended = true;
                break;
            }
        }
        if (!appended) {
            area_children_by_parent_.push_back({scope.parent_window, {entry}});
        }
    }
}

void ImGuiUiBackend::finalize_areas() {
    for (auto& bucket : area_children_by_parent_) {
        apply_area_child_z_order(bucket.second);
    }
}

bool ImGuiUiBackend::begin_table(std::string_view id, int cols, const UiTableOptions& opts) {
    before_item();
    if (cols <= 0 || cols >= IMGUI_TABLE_MAX_COLUMNS)
        return false;

    const std::string id_str = id.empty() ? std::string("##table") : std::string(id);
    const ImVec2 outer_size(
        opts.width > 0.0f ? opts.width : 0.0f,
        opts.height > 0.0f ? opts.height : 0.0f);

    bool open = false;
    bool pushed_style = false;
    // A scrolling table opens its own child window inside BeginTable.
    const bool table_scroll_y = opts.booktabs || opts.scroll_y || opts.height > 0.0f;
    if (table_scroll_y) body_capture.pause();
    if (opts.booktabs) {
        ImGuiTableFlags flags = opts.fixed_fit ? ImGuiTableFlags_SizingFixedFit : ImGuiTableFlags_None;
        if (opts.resizable)
            flags |= ImGuiTableFlags_Resizable;
        open = sternbild::begin_table(id_str.c_str(), cols, outer_size, flags);
    } else {
        ImGuiTableFlags flags =
            (opts.fixed_fit ? ImGuiTableFlags_SizingFixedFit : ImGuiTableFlags_SizingStretchProp) |
            ImGuiTableFlags_NoPadOuterX |
            ImGuiTableFlags_BordersInnerH |
            ImGuiTableFlags_BordersOuterH;
        if (opts.borders)
            flags |= ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_BordersOuterV;
        if (opts.row_bg)
            flags |= ImGuiTableFlags_RowBg;
        if (opts.resizable)
            flags |= ImGuiTableFlags_Resizable;
        if (table_scroll_y)
            flags |= ImGuiTableFlags_ScrollY;

        const ImU32 plate = look_color(look_.plate, sternbild::col::plate);
        const ImU32 rule = look_color(look_.rule, sternbild::col::rule);
        const ImU32 rule_faint = look_color(look_.rule_faint, sternbild::col::rule_faint);

        ImGui::PushStyleColor(ImGuiCol_TableBorderStrong, rule);
        ImGui::PushStyleColor(ImGuiCol_TableBorderLight, rule_faint);
        ImGui::PushStyleColor(ImGuiCol_TableHeaderBg, plate);
        ImGui::PushStyleColor(ImGuiCol_TableRowBg, IM_COL32_BLACK_TRANS);
        ImGui::PushStyleColor(
            ImGuiCol_TableRowBgAlt,
            opts.row_bg ? sternbild::with_alpha(plate, 128) : IM_COL32_BLACK_TRANS);

        open = ImGui::BeginTable(id_str.c_str(), cols, flags, outer_size);
        if (!open) ImGui::PopStyleColor(kTableStyleColorCount);
        pushed_style = open;
    }

    if (table_scroll_y) body_capture.resume();
    if (!open) return false;
    table_stack_.push_back(TableScope{pushed_style, opts.booktabs, table_scroll_y, opts.row_height, cols});
    if (table_scroll_y)
        ++table_scroll_depth_;
    ++open_table_depth_;
    flow_stack_.push_back(FlowScope{false, 0});
    return true;
}

void ImGuiUiBackend::table_setup_column(std::string_view label, float width) {
    if (open_table_depth_ <= 0)
        return;
    const std::string label_str(label);
    if (width > 0.0f) {
        ImGui::TableSetupColumn(label_str.c_str(), ImGuiTableColumnFlags_WidthFixed, width);
    } else {
        // Only the first layout needs a finite seed. Later layouts derive
        // stretch weights from the measured content.
        const float weight = ImGui::GetCurrentTable()->IsInitializing ? 1.0f : 0.0f;
        ImGui::TableSetupColumn(label_str.c_str(), ImGuiTableColumnFlags_WidthStretch, weight);
    }
}

void ImGuiUiBackend::table_headers_row() {
    clear_last_field_item();
    finish_open_canvas_for_imgui();
    if (open_table_depth_ <= 0)
        return;
    if (!table_stack_.empty() && table_stack_.back().booktabs) {
        ImGui::TableSetupScrollFreeze(0, 1);
        sternbild::table_header_row(true, table_font_);
    } else {
        ImGui::TableHeadersRow();
    }
}

void ImGuiUiBackend::table_headers_row_swatches(const std::vector<UiTableHeaderSwatch>& swatches) {
    table_headers_row();
    if (open_table_depth_ <= 0 || swatches.empty())
        return;
    ImGuiTable* table = ImGui::GetCurrentTable();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (!table || !dl)
        return;
    const float scale = (look_.text_scale > 0.0f) ? look_.text_scale : 1.0f;
    const float sw = std::round(7.0f * scale);
    const float size = sternbild::font_size::ui_small;
    ImFont* font = table_font_ ? table_font_ : sternbild::fonts().ui;
    if (!font) font = look_.ui_font ? look_.ui_font : ImGui::GetFont();
    for (const UiTableHeaderSwatch& s : swatches) {
        if (s.col_0based < 0 || s.col_0based >= table->ColumnsCount)
            continue;
        const ImGuiTableColumn& tc = table->Columns[s.col_0based];
        const char* raw_name = ImGui::TableGetColumnName(s.col_0based);
        if (!raw_name)
            continue;
        if (raw_name[0] == '>')
            ++raw_name;
        std::string upper(raw_name);
        for (char& ch : upper)
            ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        const float lw = sternbild::text_tracked_width(font, size, upper.c_str(), sternbild::metric::tracking * size);
        const float cy = std::round((table->RowPosY1 + table->RowPosY2) * 0.5f);
        const float x = s.right_aligned ? (tc.WorkMaxX - lw - sw - 6.0f) : (tc.WorkMinX + lw + 6.0f);
        dl->AddRectFilled(ImVec2(x, cy - sw * 0.5f), ImVec2(x + sw, cy + sw * 0.5f), static_cast<ImU32>(s.color));
    }
}

void ImGuiUiBackend::table_source_rows(const UiTableSourceRows& rows) {
    clear_last_field_item();
    finish_open_canvas_for_imgui();
    if (open_table_depth_ <= 0 || !rows.source.table_rows || !rows.source.table_rows->is_array())
        return;
    const nlohmann::json& arr = *rows.source.table_rows;
    const int nrows = static_cast<int>(arr.size());
    if (nrows <= 0)
        return;
    const int ncols = table_stack_.empty() ? 0 : table_stack_.back().ncols;
    if (ncols <= 0)
        return;
    const float rh = rows.row_height > 0.0f
        ? rows.row_height
        : (!table_stack_.empty() && table_stack_.back().row_height > 0.0f ? table_stack_.back().row_height
                                                                          : sternbild::metric::row);
    const bool pushed_font = (look_.mono_font != nullptr);
    if (pushed_font) {
        const float msz = look_.mono_size > 0.0f ? look_.mono_size : ImGui::GetFontSize();
        ImGui::PushFont(look_.mono_font, msz);
    }
    ImGuiListClipper clip;
    clip.Begin(nrows, rh);
    while (clip.Step()) {
        for (int r = clip.DisplayStart; r < clip.DisplayEnd; ++r) {
            ImGui::TableNextRow(ImGuiTableRowFlags_None, rh);
            const nlohmann::json& row = arr[static_cast<std::size_t>(r)];
            if (!row.is_array())
                continue;
            for (int c = 0; c < ncols; ++c) {
                ImGui::TableNextColumn();
                if (static_cast<std::size_t>(c) >= row.size())
                    continue;
                const nlohmann::json& cell = row[static_cast<std::size_t>(c)];
                std::string text;
                const char* cstr = nullptr;
                if (cell.is_string()) {
                    cstr = cell.get_ref<const std::string&>().c_str();
                } else if (!cell.is_null()) {
                    text = cell.dump();
                    cstr = text.c_str();
                } else {
                    cstr = "";
                }
                const bool is_num =
                    static_cast<std::size_t>(c) < rows.numeric.size() && rows.numeric[static_cast<std::size_t>(c)];
                if (is_num) {
                    const float w = ImGui::CalcTextSize(cstr).x;
                    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - w));
                }
                ImGui::TextUnformatted(cstr);
            }
        }
    }
    if (pushed_font)
        ImGui::PopFont();
}

void ImGuiUiBackend::table_next_row() {
    clear_last_field_item();
    finish_open_canvas_for_imgui();
    if (open_table_depth_ <= 0)
        return;
    const float rh = (!table_stack_.empty() && table_stack_.back().row_height > 0.0f)
        ? table_stack_.back().row_height
        : 0.0f;
    ImGui::TableNextRow(ImGuiTableRowFlags_None, rh);
}

bool ImGuiUiBackend::table_next_column() {
    clear_last_field_item();
    finish_open_canvas_for_imgui();
    if (open_table_depth_ <= 0)
        return false;
    return ImGui::TableNextColumn();
}

void ImGuiUiBackend::end_table() {
    clear_last_field_item();
    finish_open_canvas_for_imgui();
    if (open_table_depth_ <= 0)
        return;
    TableScope scope;
    if (!table_stack_.empty()) {
        scope = table_stack_.back();
        table_stack_.pop_back();
    }
    if (scope.scroll_y) body_capture.pause();
    if (scope.booktabs) {
        sternbild::end_table();
    } else {
        ImGui::EndTable();
        if (scope.pushed_style)
            ImGui::PopStyleColor(kTableStyleColorCount);
    }
    if (scope.scroll_y) body_capture.resume();
    if (scope.scroll_y && table_scroll_depth_ > 0)
        --table_scroll_depth_;
    if (!flow_stack_.empty())
        flow_stack_.pop_back();
    --open_table_depth_;
}

std::pair<int, bool> ImGuiUiBackend::tabs(
    std::string_view id,
    const std::vector<std::string>& items,
    std::optional<int> current) {
    before_item();
    if (items.empty())
        return {1, false};

    const int n = static_cast<int>(items.size());
    const std::string id_str = id.empty() ? std::string("##tabs") : std::string(id);

    ImGui::PushID(id_str.c_str());
    const ImGuiID storage_key = ImGui::GetID("##tabs_selected");
    ImGuiStorage* storage = ImGui::GetStateStorage();

    int active = 1;
    if (current.has_value()) {
        active = std::max(1, std::min(n, *current));
    } else {
        active = std::max(1, std::min(n, storage->GetInt(storage_key, 1)));
    }

    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (!window || window->SkipItems) {
        ImGui::PopID();
        return {active, false};
    }

    ImDrawList* dl = window->DrawList;
    ImFont* font = look_.ui_font ? look_.ui_font : ImGui::GetFont();
    const float font_size = look_.ui_size > 0.0f ? look_.ui_size : ImGui::GetFontSize();
    const float tab_h = std::max(ImGui::GetFrameHeight(), font_size + 8.0f);
    const float pad_x = 12.0f;

    const ImU32 plate = look_color(look_.plate, sternbild::col::plate);
    const ImU32 plate_hover = look_color(look_.plate_hover, sternbild::col::plate_hover);
    const ImU32 rule = look_color(look_.rule, sternbild::col::rule);
    const ImU32 mark = selection_mark(look_.accent);
    const ImU32 text_col = look_color(look_.text, sternbild::col::parchment);
    const ImU32 secondary = look_color(look_.secondary, sternbild::col::secondary);

    const bool in_row = !flow_stack_.empty() && flow_stack_.back().is_row;
    const float avail_x = ImGui::GetContentRegionAvail().x;
    const ImVec2 strip_start = ImFloor(ImGui::GetCursorScreenPos());

    bool changed = false;
    ImVec2 strip_min = strip_start;
    ImVec2 strip_max = strip_start;

    ImGui::BeginGroup();
    for (int i = 0; i < n; ++i) {
        if (i > 0)
            ImGui::SameLine(0.0f, 0.0f);

        const char* raw = items[static_cast<std::size_t>(i)].c_str();
        const char* text_end = ImGui::FindRenderedTextEnd(raw);
        const ImVec2 text_sz = font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, raw, text_end);
        const float tab_w = std::ceil(text_sz.x + 2.0f * pad_x);

        ImGui::PushID(i);
        const ImVec2 p_min = ImFloor(ImGui::GetCursorScreenPos());
        const bool clicked = ImGui::InvisibleButton("##tab_btn", ImVec2(tab_w, tab_h));
        const bool hovered = ImGui::IsItemHovered();
        const ImVec2 p_max(p_min.x + tab_w, p_min.y + tab_h);

        if (i == 0)
            strip_min = p_min;
        strip_max = p_max;

        if (clicked && active != i + 1) {
            active = i + 1;
            changed = true;
            if (!current.has_value())
                storage->SetInt(storage_key, active);
        }

        const bool is_active = (active == i + 1);
        if (is_active) {
            dl->AddRectFilled(p_min, p_max, plate);
            dl->AddRectFilled(p_min, ImVec2(p_max.x, p_min.y + 2.0f), mark);
            sternbild::rule_v(dl, p_min.x, p_min.y, p_max.y, rule);
            sternbild::rule_v(dl, p_max.x - 1.0f, p_min.y, p_max.y, rule);
        } else {
            if (hovered)
                dl->AddRectFilled(p_min, p_max, plate_hover);
            sternbild::rule_h(dl, p_min.x, p_max.x, p_max.y - 1.0f, rule);
        }

        const ImU32 ink = is_active ? text_col : (hovered ? text_col : secondary);
        const ImVec2 text_pos(
            p_min.x + std::floor((tab_w - text_sz.x) * 0.5f),
            p_min.y + std::floor((tab_h - text_sz.y) * 0.5f));
        dl->AddText(font, font_size, text_pos, ink, raw, text_end);

        ImGui::PopID();
    }

    if (!in_row && avail_x > (strip_max.x - strip_min.x)) {
        const float full_right = std::floor(strip_min.x + avail_x);
        sternbild::rule_h(dl, strip_max.x, full_right, strip_max.y - 1.0f, rule);
    }
    ImGui::EndGroup();

    record_rect_item("tabs", id_str, strip_min, strip_max);
    ImGui::PopID();
    return {active, changed};
}

bool ImGuiUiBackend::begin_tab_bar(std::string_view id) {
    before_item();
    const std::string id_str = id.empty() ? std::string("##tab_bar") : std::string(id);
    const bool open = ImGui::BeginTabBar(id_str.c_str());
    if (open)
        flow_stack_.push_back(FlowScope{false, 0});
    return open;
}

bool ImGuiUiBackend::begin_tab_item(std::string_view label) {
    clear_last_field_item();
    finish_open_canvas_for_imgui();
    const std::string label_str = label.empty() ? std::string("##tab_item") : std::string(label);
    return ImGui::BeginTabItem(label_str.c_str());
}

void ImGuiUiBackend::end_tab_item() {
    clear_last_field_item();
    finish_open_canvas_for_imgui();
    ImGui::EndTabItem();
}

void ImGuiUiBackend::end_tab_bar() {
    clear_last_field_item();
    finish_open_canvas_for_imgui();
    if (!flow_stack_.empty())
        flow_stack_.pop_back();
    ImGui::EndTabBar();
}

bool ImGuiUiBackend::collapsing_header(std::string_view label, bool default_open) {
    before_item();
    const std::string label_str(label);
    const ImGuiTreeNodeFlags flags =
        default_open ? ImGuiTreeNodeFlags_DefaultOpen : ImGuiTreeNodeFlags_None;
    const bool open = ImGui::CollapsingHeader(label_str.c_str(), flags);
    record_last_item("collapsing_header", label_str);
    return open;
}

std::pair<float, float> ImGuiUiBackend::avail_size() {
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float w = !field_row_stack_.empty()
        ? field_row_stack_.back().metrics.control_w
        : std::max(0.0f, avail.x);
    return {std::max(0.0f, w), std::max(0.0f, avail.y)};
}

// ---- Widgets & controls -----------------------------------------------------

void ImGuiUiBackend::text(std::string_view content, bool muted, bool mono) {
    const bool wrap = !mono && !manual_same_line_pending_ &&
        (flow_stack_.empty() || !flow_stack_.back().is_row);
    before_item();
    ImFont* font = mono ? look_.mono_font : look_.ui_font;
    const float size = mono
        ? (look_.mono_size > 0.0f ? look_.mono_size : 13.0f)
        : (look_.ui_size > 0.0f ? look_.ui_size : 15.0f);
    const ImU32 color = muted
        ? look_color(look_.secondary, sternbild::col::secondary)
        : look_color(look_.text, sternbild::col::parchment);

    const bool pushed_font = (font != nullptr);
    if (pushed_font)
        ImGui::PushFont(font, size);
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    if (wrap)
        ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(content.data(), content.data() + content.size());
    if (ImGuiWindow* win = ImGui::GetCurrentWindow(); win && !win->SkipItems) {
        if (ImDrawList* dl = ImGui::GetWindowDrawList()) {
            const ImVec2 rmin = ImGui::GetItemRectMin();
            const ImVec2 rmax = ImGui::GetItemRectMax();
            const ImVec2 cmin = dl->GetClipRectMin();
            const ImVec2 cmax = dl->GetClipRectMax();
            const int region_id = window_region_stack_.empty() ? 0 : window_region_stack_.back();
            const bool check_vert = (scroll_depth_ == 0 && table_scroll_depth_ == 0);
            record_text_item(content, rmin.x, rmin.y, rmax.x, rmax.y, cmin, cmax, region_id, check_vert, false);
        }
    }
    if (wrap)
        ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
    if (pushed_font)
        ImGui::PopFont();
}

bool ImGuiUiBackend::button(std::string_view label, float width, float height) {
    before_item();
    const std::string label_str(label);
    const bool clicked = ImGui::Button(label_str.c_str(), ImVec2(width, height));
    record_last_item("button", label_str);
    return clicked;
}

bool ImGuiUiBackend::small_button(std::string_view label) {
    before_item();
    const std::string label_str(label);
    const bool clicked = ImGui::SmallButton(label_str.c_str());
    record_last_item("small_button", label_str);
    return clicked;
}

std::pair<bool, bool> ImGuiUiBackend::checkbox(std::string_view label, bool value) {
    before_item();
    const std::string label_str(label);
    bool current = value;
    const bool changed = ImGui::Checkbox(label_str.c_str(), &current);
    record_last_item("checkbox", label_str);
    return {current, changed};
}

std::pair<bool, bool> ImGuiUiBackend::toggle(std::string_view label, bool value) {
    before_item();
    const std::string label_str(label);
    const char* raw = label_str.c_str();
    const char* text_end = ImGui::FindRenderedTextEnd(raw);
    const bool has_visible_label = (text_end > raw);

    ImFont* font = look_.ui_font ? look_.ui_font : ImGui::GetFont();
    const float font_size = look_.ui_size > 0.0f ? look_.ui_size : ImGui::GetFontSize();
    const ImGuiStyle& st = ImGui::GetStyle();

    constexpr float kTrackWidth = 34.0f;
    const float h = ImGui::GetFrameHeight();
    const ImVec2 label_sz = has_visible_label
        ? font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, raw, text_end)
        : ImVec2(0.0f, 0.0f);
    const float gap = has_visible_label ? st.ItemInnerSpacing.x : 0.0f;
    const float total_w = kTrackWidth + gap + label_sz.x;

    const ImVec2 pos = ImFloor(ImGui::GetCursorScreenPos());
    const char* id_cstr = label_str.empty() ? "##toggle" : raw;
    const bool clicked = ImGui::InvisibleButton(id_cstr, ImVec2(total_w, h));
    const bool hovered = ImGui::IsItemHovered();
    const bool next = clicked ? !value : value;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (dl) {
        const ImU32 plate = look_color(look_.plate, sternbild::col::plate);
        const ImU32 plate_hover = look_color(look_.plate_hover, sternbild::col::plate_hover);
        const ImU32 rule = look_color(look_.rule, sternbild::col::rule);
        const ImU32 parchment = look_color(look_.text, sternbild::col::parchment);
        const ImU32 ground = look_color(look_.ground, sternbild::col::ground);

        const ImVec2 track_min = pos;
        const ImVec2 track_max(pos.x + kTrackWidth, pos.y + h);
        const ImU32 track_fill = next ? selection_mark(look_.accent) : (hovered ? plate_hover : plate);
        dl->AddRectFilled(track_min, track_max, track_fill);
        dl->AddRect(track_min, track_max, rule, 0.0f, 1.0f);

        const float inset = std::min(3.0f, std::max(1.0f, std::floor(h * 0.15f)));
        const float thumb_sz = std::max(4.0f, h - 2.0f * inset);
        const float thumb_x = next ? (track_max.x - inset - thumb_sz) : (track_min.x + inset);
        const float thumb_y = track_min.y + inset;
        const ImU32 thumb_col = next ? ground : parchment;
        dl->AddRectFilled(
            ImVec2(thumb_x, thumb_y),
            ImVec2(thumb_x + thumb_sz, thumb_y + thumb_sz),
            thumb_col);

        if (has_visible_label) {
            const float text_x = track_max.x + gap;
            const float text_y = pos.y + std::floor((h - label_sz.y) * 0.5f);
            dl->AddText(font, font_size, ImVec2(text_x, text_y), parchment, raw, text_end);
        }
    }

    record_last_item("toggle", label_str);
    return {next, clicked};
}

std::pair<double, bool> ImGuiUiBackend::slider(
    std::string_view label,
    double value,
    double min_v,
    double max_v) {
    return slider_ex(label, value, min_v, max_v, UiSliderOptions{});
}

std::pair<double, bool> ImGuiUiBackend::slider_ex(
    std::string_view label,
    double value,
    double min_v,
    double max_v,
    const UiSliderOptions& opts) {
    before_item();
    const std::string label_str(label);
    double lo = min_v;
    double hi = max_v;
    if (lo > hi)
        std::swap(lo, hi);
    double current = value;
    const char* fmt = opts.format.empty() ? "%.3f" : opts.format.c_str();
    ImGuiSliderFlags flags = ImGuiSliderFlags_AlwaysClamp;
    if (opts.logarithmic)
        flags |= ImGuiSliderFlags_Logarithmic;

    const char* raw = label_str.c_str();
    const char* label_end = ImGui::FindRenderedTextEnd(raw);
    if (label_end <= raw) {
        const bool changed = ImGui::SliderScalar(
            raw,
            ImGuiDataType_Double,
            &current,
            &lo,
            &hi,
            fmt,
            flags);
        record_last_item("slider", label_str);
        return {current, changed};
    }

    const std::string_view vis_label(raw, static_cast<std::size_t>(label_end - raw));
    const float total_w = consume_field_row_width();
    const FieldRowMetrics m = compute_field_row_metrics(total_w, /*has_value=*/true);
    const ImVec2 origin = ImFloor(ImGui::GetCursorScreenPos());
    const float row_h = ImGui::GetFrameHeight();

    ImGui::PushID(raw);
    ImGui::BeginGroup();
    if (m.label_w > 0.0f)
        draw_field_label_column(origin, m.label_w, row_h, vis_label);

    const float ctrl_x = origin.x + m.label_w + m.label_gap;
    const ImVec2 track_pos(ctrl_x, origin.y);
    ImGui::SetCursorScreenPos(track_pos);
    ImGui::SetNextItemWidth(m.control_w);

    const ImGuiID track_id = ImGui::GetID("##track");
    const bool editing_text =
        slider_will_open_temp_input(track_id, track_pos, ImVec2(ctrl_x + m.control_w, origin.y + row_h));
    const char* track_fmt = editing_text ? fmt : "";
    const ImGuiSliderFlags track_flags = flags | (editing_text ? 0 : ImGuiSliderFlags_NoRoundToFormat);
    const bool changed = ImGui::SliderScalar(
        "##track",
        ImGuiDataType_Double,
        &current,
        &lo,
        &hi,
        track_fmt,
        track_flags);
    const LastFieldItemState track_state{
        /*valid=*/true,
        /*active=*/ImGui::IsItemActive(),
        /*hovered=*/ImGui::IsItemHovered(ImGuiHoveredFlags_None),
        /*hovered_allow_disabled=*/ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled),
        /*deactivated_after_edit=*/ImGui::IsItemDeactivatedAfterEdit(),
    };
    const ImVec2 track_min = ImGui::GetItemRectMin();
    const ImVec2 track_max = ImGui::GetItemRectMax();

    if (m.value_w > 0.0f) {
        char val_buf[128];
        const int n_chars = std::snprintf(val_buf, sizeof(val_buf), fmt, current);
        const std::string_view val_sv = (n_chars > 0)
            ? std::string_view(val_buf, std::min<std::size_t>(static_cast<std::size_t>(n_chars), sizeof(val_buf) - 1))
            : std::string_view();
        const float val_x = ctrl_x + m.control_w + m.value_gap;
        draw_field_value_column(ImVec2(val_x, origin.y), m.value_w, row_h, val_sv);
    }

    ImGui::EndGroup();
    ImGui::PopID();
    last_field_item_ = track_state;
    record_rect_item("slider", label_str, track_min, track_max);
    return {current, changed};
}

std::pair<int, bool> ImGuiUiBackend::slider_int(
    std::string_view label,
    int value,
    int min_v,
    int max_v) {
    return slider_int_ex(label, value, min_v, max_v, UiSliderOptions{});
}

std::pair<int, bool> ImGuiUiBackend::slider_int_ex(
    std::string_view label,
    int value,
    int min_v,
    int max_v,
    const UiSliderOptions& opts) {
    before_item();
    const std::string label_str(label);
    int lo = min_v;
    int hi = max_v;
    if (lo > hi)
        std::swap(lo, hi);
    int current = value;
    const char* fmt = opts.format.empty() ? "%d" : opts.format.c_str();
    ImGuiSliderFlags flags = ImGuiSliderFlags_AlwaysClamp;
    if (opts.logarithmic)
        flags |= ImGuiSliderFlags_Logarithmic;

    const char* raw = label_str.c_str();
    const char* label_end = ImGui::FindRenderedTextEnd(raw);
    if (label_end <= raw) {
        const bool changed = ImGui::SliderInt(raw, &current, lo, hi, fmt, flags);
        record_last_item("slider_int", label_str);
        return {current, changed};
    }

    const std::string_view vis_label(raw, static_cast<std::size_t>(label_end - raw));
    const float total_w = consume_field_row_width();
    const FieldRowMetrics m = compute_field_row_metrics(total_w, /*has_value=*/true);
    const ImVec2 origin = ImFloor(ImGui::GetCursorScreenPos());
    const float row_h = ImGui::GetFrameHeight();

    ImGui::PushID(raw);
    ImGui::BeginGroup();
    if (m.label_w > 0.0f)
        draw_field_label_column(origin, m.label_w, row_h, vis_label);

    const float ctrl_x = origin.x + m.label_w + m.label_gap;
    const ImVec2 track_pos(ctrl_x, origin.y);
    ImGui::SetCursorScreenPos(track_pos);
    ImGui::SetNextItemWidth(m.control_w);

    const ImGuiID track_id = ImGui::GetID("##track");
    const bool editing_text =
        slider_will_open_temp_input(track_id, track_pos, ImVec2(ctrl_x + m.control_w, origin.y + row_h));
    const char* track_fmt = editing_text ? fmt : "";
    const bool changed = ImGui::SliderInt("##track", &current, lo, hi, track_fmt, flags);
    const LastFieldItemState track_state{
        /*valid=*/true,
        /*active=*/ImGui::IsItemActive(),
        /*hovered=*/ImGui::IsItemHovered(ImGuiHoveredFlags_None),
        /*hovered_allow_disabled=*/ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled),
        /*deactivated_after_edit=*/ImGui::IsItemDeactivatedAfterEdit(),
    };
    const ImVec2 track_min = ImGui::GetItemRectMin();
    const ImVec2 track_max = ImGui::GetItemRectMax();

    if (m.value_w > 0.0f) {
        char val_buf[128];
        const int n_chars = std::snprintf(val_buf, sizeof(val_buf), fmt, current);
        const std::string_view val_sv = (n_chars > 0)
            ? std::string_view(val_buf, std::min<std::size_t>(static_cast<std::size_t>(n_chars), sizeof(val_buf) - 1))
            : std::string_view();
        const float val_x = ctrl_x + m.control_w + m.value_gap;
        draw_field_value_column(ImVec2(val_x, origin.y), m.value_w, row_h, val_sv);
    }

    ImGui::EndGroup();
    ImGui::PopID();
    last_field_item_ = track_state;
    record_rect_item("slider_int", label_str, track_min, track_max);
    return {current, changed};
}

std::tuple<double, double, bool> ImGuiUiBackend::range(
    std::string_view label,
    double lo,
    double hi,
    double min_v,
    double max_v,
    const UiSliderOptions& opts) {
    before_item();
    const std::string label_str(label);
    if (min_v > max_v)
        std::swap(min_v, max_v);
    const double clamped_lo = std::max(min_v, std::min(max_v, lo));
    const double clamped_hi = std::max(clamped_lo, std::min(max_v, hi));
    const char* fmt = opts.format.empty() ? "%.3f" : opts.format.c_str();

    const char* raw = label_str.c_str();
    const char* label_end = ImGui::FindRenderedTextEnd(raw);
    if (label_end <= raw) {
        float flo = static_cast<float>(clamped_lo);
        float fhi = static_cast<float>(clamped_hi);
        const float fmin = static_cast<float>(min_v);
        const float fmax = static_cast<float>(max_v);
        float speed = static_cast<float>((max_v - min_v) * 0.005);
        if (speed <= 0.0f || !std::isfinite(speed))
            speed = 0.01f;

        ImGuiSliderFlags flags = ImGuiSliderFlags_AlwaysClamp;
        if (opts.logarithmic)
            flags |= ImGuiSliderFlags_Logarithmic;

        const bool changed = ImGui::DragFloatRange2(
            raw,
            &flo,
            &fhi,
            speed,
            fmin,
            fmax,
            fmt,
            nullptr,
            flags);
        record_last_item("range", label_str);

        if (!changed)
            return {clamped_lo, clamped_hi, false};

        double next_lo = std::max(min_v, std::min(max_v, static_cast<double>(flo)));
        double next_hi = std::max(min_v, std::min(max_v, static_cast<double>(fhi)));
        if (next_lo > next_hi)
            next_hi = next_lo;
        return {next_lo, next_hi, true};
    }

    const std::string_view vis_label(raw, static_cast<std::size_t>(label_end - raw));
    const float total_w = consume_field_row_width();
    const FieldRowMetrics m = compute_field_row_metrics(total_w, /*has_value=*/true);
    const ImVec2 origin = ImFloor(ImGui::GetCursorScreenPos());
    const float row_h = ImGui::GetFrameHeight();

    ImGui::PushID(raw);
    ImGui::BeginGroup();
    if (m.label_w > 0.0f)
        draw_field_label_column(origin, m.label_w, row_h, vis_label);

    const float ctrl_x = origin.x + m.label_w + m.label_gap;
    ImGui::SetCursorScreenPos(ImVec2(ctrl_x, origin.y));
    ImGui::InvisibleButton("##range_track", ImVec2(m.control_w, row_h));
    const ImGuiID track_id = ImGui::GetItemID();
    const bool hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_None);
    const bool hovered_allow_disabled = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled);
    const bool active = ImGui::IsItemActive();
    const ImVec2 track_min = ImGui::GetItemRectMin();
    const ImVec2 track_max = ImGui::GetItemRectMax();

    const float grab_pad = std::min(2.0f, std::max(0.0f, std::floor((m.control_w - 2.0f) * 0.25f)));
    const float inner_w = std::max(1.0f, m.control_w - 2.0f * grab_pad);
    const float desired_grab_w = std::min(
        std::max(8.0f, ImGui::GetStyle().GrabMinSize),
        std::max(4.0f, std::floor(m.control_w * 0.14f)));
    const float grab_w = std::clamp(desired_grab_w, 1.0f, inner_w);
    const float span_w = std::max(0.0f, inner_w - grab_w);

    double next_lo = clamped_lo;
    double next_hi = clamped_hi;
    bool changed = false;

    ImGuiStorage* storage = ImGui::GetStateStorage();
    int active_handle = storage->GetInt(track_id, 0);
    if (ImGui::IsItemActivated()) {
        const float mx = ImGui::GetIO().MousePos.x;
        const float t0 = static_cast<float>(range_value_to_norm(next_lo, min_v, max_v, opts.logarithmic));
        const float t1 = static_cast<float>(range_value_to_norm(next_hi, min_v, max_v, opts.logarithmic));
        const float cx0 = track_min.x + grab_pad + t0 * span_w + grab_w * 0.5f;
        const float cx1 = track_min.x + grab_pad + t1 * span_w + grab_w * 0.5f;
        active_handle = (std::fabs(mx - cx0) <= std::fabs(mx - cx1)) ? 1 : 2;
        storage->SetInt(track_id, active_handle);
    }
    if (active && max_v > min_v && span_w > 0.0f) {
        const float mx = ImGui::GetIO().MousePos.x;
        if (ImGui::IsMousePosValid(&ImGui::GetIO().MousePos)) {
            const double norm = static_cast<double>((mx - (track_min.x + grab_pad + grab_w * 0.5f)) / span_w);
            const double target = range_norm_to_value(norm, min_v, max_v, opts.logarithmic);
            if (active_handle == 1) {
                const double cand = std::min(target, next_hi);
                if (std::fabs(cand - next_lo) > 1e-12) {
                    next_lo = cand;
                    changed = true;
                }
            } else {
                const double cand = std::max(target, next_lo);
                if (std::fabs(cand - next_hi) > 1e-12) {
                    next_hi = cand;
                    changed = true;
                }
            }
        }
        if (changed)
            ImGui::MarkItemEdited(track_id);
    } else if (!active) {
        active_handle = 0;
    }

    const LastFieldItemState track_state{
        /*valid=*/true,
        /*active=*/active,
        /*hovered=*/hovered,
        /*hovered_allow_disabled=*/hovered_allow_disabled,
        /*deactivated_after_edit=*/ImGui::IsItemDeactivatedAfterEdit(),
    };

    if (ImDrawList* dl = ImGui::GetWindowDrawList()) {
        const ImU32 frame_col = ImGui::GetColorU32(
            active ? ImGuiCol_FrameBgActive : hovered ? ImGuiCol_FrameBgHovered : ImGuiCol_FrameBg);
        const ImU32 rule_col = look_color(look_.rule, sternbild::col::rule);
        const ImU32 band = has_custom_accent(look_.accent)
            ? sternbild::with_alpha(look_.accent, 96) : sternbild::col::selection_surface;
        const ImU32 grab_idle = ImGui::GetColorU32(ImGuiCol_SliderGrab);
        const ImU32 grab_act = ImGui::GetColorU32(ImGuiCol_SliderGrabActive);

        dl->AddRectFilled(track_min, track_max, frame_col, ImGui::GetStyle().FrameRounding);
        dl->AddRect(track_min, track_max, rule_col, ImGui::GetStyle().FrameRounding, ImDrawFlags_None, 1.0f);

        const float t0 = static_cast<float>(range_value_to_norm(next_lo, min_v, max_v, opts.logarithmic));
        const float t1 = static_cast<float>(range_value_to_norm(next_hi, min_v, max_v, opts.logarithmic));
        const float min_handle_x = track_min.x + grab_pad;
        const float max_handle_x = std::max(min_handle_x, track_max.x - grab_pad - grab_w);
        const float x0 = std::clamp(std::floor(min_handle_x + t0 * span_w), min_handle_x, max_handle_x);
        const float x1 = std::clamp(std::floor(min_handle_x + t1 * span_w), min_handle_x, max_handle_x);
        const float gy0 = track_min.y + grab_pad;
        const float gy1 = std::max(gy0 + 1.0f, track_max.y - grab_pad);

        const float bar_x0 = x0 + grab_w * 0.5f;
        const float bar_x1 = x1 + grab_w * 0.5f;
        if (bar_x1 > bar_x0 && gy1 - gy0 > 4.0f) {
            dl->AddRectFilled(
                ImVec2(bar_x0, gy0 + 2.0f),
                ImVec2(bar_x1, std::max(gy0 + 3.0f, gy1 - 2.0f)),
                band);
        }
        dl->AddRectFilled(
            ImVec2(x0, gy0),
            ImVec2(x0 + grab_w, gy1),
            (active && active_handle == 1) ? grab_act : grab_idle,
            ImGui::GetStyle().GrabRounding);
        dl->AddRectFilled(
            ImVec2(x1, gy0),
            ImVec2(x1 + grab_w, gy1),
            (active && active_handle == 2) ? grab_act : grab_idle,
            ImGui::GetStyle().GrabRounding);
    }

    if (m.value_w > 0.0f) {
        char lo_buf[64];
        char hi_buf[64];
        std::snprintf(lo_buf, sizeof(lo_buf), fmt, next_lo);
        std::snprintf(hi_buf, sizeof(hi_buf), fmt, next_hi);
        const std::string val_str = std::string(lo_buf) + ".." + hi_buf;
        const float val_x = ctrl_x + m.control_w + m.value_gap;
        draw_field_value_column(ImVec2(val_x, origin.y), m.value_w, row_h, val_str);
    }

    ImGui::EndGroup();
    ImGui::PopID();
    last_field_item_ = track_state;
    record_rect_item("range", label_str, track_min, track_max);
    return {next_lo, next_hi, changed};
}

std::pair<std::string, bool> ImGuiUiBackend::input_text(
    std::string_view label,
    std::string_view value,
    const UiInputTextOptions& opts) {
    before_item();
    const std::string label_str(label);
    const std::size_t max_len = std::max<std::size_t>(
        1,
        std::min<std::size_t>(opts.max_length, limits::kInputTextBytesMax));

    const std::string initial = truncate_utf8(value, max_len);
    std::vector<char> buf(max_len + 1, '\0');
    if (!initial.empty())
        std::memcpy(buf.data(), initial.data(), initial.size());

    ImGuiInputTextFlags flags = ImGuiInputTextFlags_None;
    if (opts.enter_only)
        flags |= ImGuiInputTextFlags_EnterReturnsTrue;

    const bool returned = ImGui::InputTextWithHint(
        label_str.c_str(),
        opts.hint.c_str(),
        buf.data(),
        buf.size(),
        flags);
    const bool changed = opts.enter_only
        ? (returned || ImGui::IsItemDeactivatedAfterEdit())
        : returned;
    record_last_item("input_text", label_str);

    const std::string out = truncate_utf8(std::string_view(buf.data()), max_len);
    return {out, changed};
}

std::pair<int, bool> ImGuiUiBackend::combo(
    std::string_view label,
    int current,
    const std::vector<std::string>& items) {
    before_item();
    if (items.empty())
        return {1, false};

    const int n = static_cast<int>(items.size());
    int cur = std::max(1, std::min(n, current));
    bool changed = false;
    const std::string label_str(label);
    const char* preview = items[static_cast<std::size_t>(cur - 1)].c_str();

    if (ImGui::BeginCombo(label_str.c_str(), preview)) {
        for (int i = 0; i < n; ++i) {
            ImGui::PushID(i);
            const bool selected = (cur == i + 1);
            if (ImGui::Selectable(items[static_cast<std::size_t>(i)].c_str(), selected)) {
                if (cur != i + 1) {
                    cur = i + 1;
                    changed = true;
                }
            }
            if (selected)
                ImGui::SetItemDefaultFocus();
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }

    record_last_item("combo", label_str);
    return {cur, changed};
}

std::pair<int, bool> ImGuiUiBackend::segmented(
    std::string_view label,
    int current,
    const std::vector<std::string>& items) {
    before_item();
    if (items.empty())
        return {1, false};

    const int n = static_cast<int>(items.size());
    int cur = std::max(1, std::min(n, current));
    bool changed = false;

    const std::string label_str(label);
    const char* raw_label = label_str.c_str();
    const char* label_end = ImGui::FindRenderedTextEnd(raw_label);
    const bool has_visible_label = (label_end > raw_label);

    ImFont* font = look_.ui_font ? look_.ui_font : ImGui::GetFont();
    const float font_size = look_.ui_size > 0.0f ? look_.ui_size : ImGui::GetFontSize();
    const float h = ImGui::GetFrameHeight();
    constexpr float kPadX = 10.0f;

    const ImU32 mark = selection_mark(look_.accent);
    const ImU32 ground = look_color(look_.ground, sternbild::col::ground);
    const ImU32 plate = look_color(look_.plate, sternbild::col::plate);
    const ImU32 plate_hover = look_color(look_.plate_hover, sternbild::col::plate_hover);
    const ImU32 rule_faint = look_color(look_.rule_faint, sternbild::col::rule_faint);
    const ImU32 text_col = look_color(look_.text, sternbild::col::parchment);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 strip_min = ImFloor(ImGui::GetCursorScreenPos());
    ImVec2 strip_max = strip_min;

    ImGui::PushID(label_str.empty() ? "##segmented" : raw_label);
    ImGui::BeginGroup();
    for (int i = 0; i < n; ++i) {
        if (i > 0)
            ImGui::SameLine(0.0f, 0.0f);

        const char* item_raw = items[static_cast<std::size_t>(i)].c_str();
        const char* item_end = ImGui::FindRenderedTextEnd(item_raw);
        const ImVec2 text_sz = font->CalcTextSizeA(font_size, FLT_MAX, 0.0f, item_raw, item_end);
        const float seg_w = std::ceil(text_sz.x + 2.0f * kPadX);

        ImGui::PushID(i);
        const ImVec2 p_min = ImFloor(ImGui::GetCursorScreenPos());
        const bool clicked = ImGui::InvisibleButton("##seg_btn", ImVec2(seg_w, h));
        const bool hovered = ImGui::IsItemHovered();
        const ImVec2 p_max(p_min.x + seg_w, p_min.y + h);

        if (i == 0)
            strip_min = p_min;
        strip_max = p_max;

        if (clicked && cur != i + 1) {
            cur = i + 1;
            changed = true;
        }

        const bool selected = (cur == i + 1);
        if (dl) {
            const ImU32 fill = selected ? mark : (hovered ? plate_hover : plate);
            const ImU32 ink = selected ? ground : text_col;
            dl->AddRectFilled(p_min, p_max, fill);
            dl->AddRect(p_min, p_max, rule_faint, 0.0f, 1.0f);
            const ImVec2 text_pos(
                p_min.x + std::floor((seg_w - text_sz.x) * 0.5f),
                p_min.y + std::floor((h - text_sz.y) * 0.5f));
            dl->AddText(font, font_size, text_pos, ink, item_raw, item_end);
        }

        ImGui::PopID();
    }

    if (has_visible_label) {
        ImGui::SameLine(0.0f, ImGui::GetStyle().ItemInnerSpacing.x);
        ImGui::AlignTextToFramePadding();
        const bool pushed_font = (look_.ui_font != nullptr);
        if (pushed_font)
            ImGui::PushFont(look_.ui_font, font_size);
        ImGui::PushStyleColor(ImGuiCol_Text, text_col);
        ImGui::TextUnformatted(raw_label, label_end);
        ImGui::PopStyleColor();
        if (pushed_font)
            ImGui::PopFont();
    }
    ImGui::EndGroup();

    record_rect_item("segmented", label_str, strip_min, strip_max);
    ImGui::PopID();
    return {cur, changed};
}

bool ImGuiUiBackend::selectable(std::string_view label, bool selected) {
    before_item();
    const std::string label_str(label);
    const ImGuiSelectableFlags flags =
        (open_table_depth_ > 0) ? ImGuiSelectableFlags_SpanAllColumns : ImGuiSelectableFlags_None;
    const bool clicked = ImGui::Selectable(label_str.c_str(), selected, flags);
    record_last_item("selectable", label_str);
    return clicked;
}

void ImGuiUiBackend::progress_bar(float fraction, std::optional<std::string_view> label) {
    before_item();
    caliper_host::ViewLoading::note_panel_loading_surface(true);
    const float clamped = std::isnan(fraction)
        ? 0.0f
        : std::max(0.0f, std::min(1.0f, fraction));
    const std::string label_str = label.has_value() ? std::string(*label) : std::string();
    const char* overlay = label.has_value() ? label_str.c_str() : nullptr;
    const float width = !field_row_stack_.empty() ? field_row_stack_.back().metrics.control_w : -FLT_MIN;
    ImGui::ProgressBar(clamped, ImVec2(width, 0.0f), overlay);
    record_last_item("progress_bar", label_str);
}

void ImGuiUiBackend::tooltip(std::string_view text) {
    if (item_hovered(/*allow_disabled=*/true)) {
        const std::string text_str(text);
        ImGui::SetTooltip("%s", text_str.c_str());
    }
}

UiCanvasInput ImGuiUiBackend::image(
    std::string_view id,
    int img_w,
    int img_h,
    const std::uint32_t* rgba_pixels,
    float disp_w,
    float disp_h,
    bool border) {
    UiImageOptions opts;
    opts.border = border;
    return image_ex(id, img_w, img_h, rgba_pixels, disp_w, disp_h, opts);
}

UiCanvasInput ImGuiUiBackend::image_ex(
    std::string_view id,
    int img_w,
    int img_h,
    const std::uint32_t* rgba_pixels,
    float disp_w,
    float disp_h,
    const UiImageOptions& opts) {
    before_item();

    const float eff_w = std::max(1.0f, disp_w);
    const float eff_h = std::max(1.0f, disp_h);
    const std::string id_str = id.empty() ? std::string("##image") : std::string(id);

    ImGui::InvisibleButton(
        id_str.c_str(),
        ImVec2(eff_w, eff_h),
        ImGuiButtonFlags_MouseButtonLeft |
            ImGuiButtonFlags_MouseButtonRight |
            ImGuiButtonFlags_MouseButtonMiddle);
    const ImVec2 rmin = ImGui::GetItemRectMin();
    const ImVec2 rmax = ImGui::GetItemRectMax();

    record_rect_item("image", id_str, rmin, rmax);

    UiCanvasInput inp = capture_last_item_canvas_input(rmin, rmax);
    if (inp.hovered && img_w > 0 && img_h > 0) {
        const float actual_w = std::max(1.0f, rmax.x - rmin.x);
        const float actual_h = std::max(1.0f, rmax.y - rmin.y);
        const int tx = static_cast<int>(std::floor((inp.x / actual_w) * static_cast<float>(img_w)));
        const int ty = static_cast<int>(std::floor((inp.y / actual_h) * static_cast<float>(img_h)));
        inp.tex_x = std::clamp(tx, 0, img_w - 1);
        inp.tex_y = std::clamp(ty, 0, img_h - 1);
    }

    const std::string space = opts.key.has_value()
        ? (opts.key_space.empty() ? std::string("default") : opts.key_space)
        : std::string();
    if (opts.key.has_value()) {
        inp.space = space;
        if (inp.hovered || inp.clicked.left) {
            UiPickData pk;
            pk.key = *opts.key;
            pk.space = space;
            pk.panel = panel_id_;
            pk.entity = id_str;
            if (auto iv = opts.key->as_int()) {
                pk.index = *iv;
                pk.row = *iv;
            }
            pk.x = static_cast<double>(inp.x);
            pk.y = static_cast<double>(inp.y);
            if (inp.hovered)
                inp.hover_pick = pk;
            if (inp.clicked.left && opts.selectable)
                inp.pick = std::move(pk);
        }
    }

    if (ImDrawList* dl = ImGui::GetWindowDrawList()) {
        draw_rgba_image(dl, panel_min_, panel_max_, rmin, rmax, img_w, img_h, rgba_pixels, opts.border);
        if (opts.key.has_value()) {
            draw_image_rect_highlights(
                dl, panel_min_, panel_max_, rmin, rmax,
                space, opts.key, img_w, img_h, opts.auto_highlight,
                inp.hover_pick, inp.pick);
        }
    }

    return inp;
}

UiCanvasInput ImGuiUiBackend::image_source(
    std::string_view id,
    const UiSourceImageRequest& req,
    float disp_w,
    float disp_h) {
    before_item();

    const std::string id_str = id.empty() ? std::string("##image") : std::string(id);
    const std::string widget_key = "img:" + id_str;

    ImTextureRef tex_ref;
    int img_w = 0;
    int img_h = 0;
    int channels = 0;
    bool chw = false;
    const bool dims_ok = parse_ui_source_image_dims(req.source, /*scalar_only=*/false, &img_w, &img_h, &channels, &chw);
    const bool has_tex = dims_ok && resolve_source_texture_ref(widget_key, req, &tex_ref, &img_w, &img_h);

    const float eff_w = std::max(1.0f, disp_w > 0.0f ? disp_w : static_cast<float>(std::max(1, img_w)));
    const float eff_h = std::max(1.0f, disp_h > 0.0f ? disp_h : static_cast<float>(std::max(1, img_h)));

    ImGui::InvisibleButton(
        id_str.c_str(),
        ImVec2(eff_w, eff_h),
        ImGuiButtonFlags_MouseButtonLeft |
            ImGuiButtonFlags_MouseButtonRight |
            ImGuiButtonFlags_MouseButtonMiddle);
    const ImVec2 rmin = ImGui::GetItemRectMin();
    const ImVec2 rmax = ImGui::GetItemRectMax();

    record_rect_item("image", id_str, rmin, rmax);

    const std::string resolved_space = !req.key_space.empty() ? req.key_space : req.source.source_id;
    UiCanvasInput inp = capture_last_item_canvas_input(rmin, rmax);
    if (!resolved_space.empty())
        inp.space = resolved_space;

    if (img_w > 0 && img_h > 0 && (inp.hovered || inp.clicked.left)) {
        const float actual_w = std::max(1.0f, rmax.x - rmin.x);
        const float actual_h = std::max(1.0f, rmax.y - rmin.y);
        const int tx = std::clamp(
            static_cast<int>(std::floor((inp.x / actual_w) * static_cast<float>(img_w))),
            0,
            img_w - 1);
        const int ty = std::clamp(
            static_cast<int>(std::floor((inp.y / actual_h) * static_cast<float>(img_h))),
            0,
            img_h - 1);
        const std::int64_t texel_index =
            static_cast<std::int64_t>(ty) * static_cast<std::int64_t>(img_w) + static_cast<std::int64_t>(tx);
        inp.tex_x = tx;
        inp.tex_y = ty;
        inp.texel_index = texel_index;

        UiPickData pk = build_source_texel_pick(req, id_str, img_w, img_h, channels, tx, ty);
        if (inp.hovered)
            inp.hover_pick = pk;
        if (inp.clicked.left && req.selectable)
            inp.pick = std::move(pk);
    }

    if (has_tex) {
        if (ImDrawList* dl = ImGui::GetWindowDrawList()) {
            draw_source_texture_rect(dl, panel_min_, panel_max_, rmin, rmax, tex_ref, img_w, img_h, req.border);
            draw_image_rect_highlights(
                dl, panel_min_, panel_max_, rmin, rmax,
                resolved_space, req.key, img_w, img_h, req.auto_highlight,
                inp.hover_pick, inp.pick);
        }
    }

    return inp;
}

}  // namespace caliper_ui
