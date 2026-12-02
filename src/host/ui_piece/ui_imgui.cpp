#include "ui_piece/ui_imgui_internal.h"

#include "caliper_codes.gen.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/ui_recovery.h"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace caliper_ui {
namespace {

ImFont* font_or_current(ImFont* font) {
    return font ? font : ImGui::GetFont();
}

bool limits_equal(const UiFrameLimits& a, const UiFrameLimits& b) {
    return a.max_memory_bytes == b.max_memory_bytes &&
           a.max_steps == b.max_steps &&
           a.max_frame_ms == b.max_frame_ms &&
           a.max_widgets == b.max_widgets &&
           a.max_plot_points == b.max_plot_points &&
           a.max_commands == b.max_commands &&
           a.max_canvas_primitives == b.max_canvas_primitives &&
           a.max_heatmap_cells == b.max_heatmap_cells &&
           a.max_image_pixels == b.max_image_pixels &&
           a.max_scene_views == b.max_scene_views &&
           a.max_scene_points == b.max_scene_points &&
           a.max_anim_channels == b.max_anim_channels;
}

}  // namespace

bool imgui_mouse_dragged_before_release(const ImGuiIO& io, int button) {
    if (button < 0 || button >= IM_ARRAYSIZE(io.MouseDragMaxDistanceSqr))
        return false;
    const float thresh = io.MouseDragThreshold;
    const float thresh_sq = thresh * thresh;
    if (io.MouseDragMaxDistanceSqr[button] >= thresh_sq)
        return true;
    if (ImGui::IsMousePosValid(&io.MousePos) && ImGui::IsMousePosValid(&io.MouseClickedPos[button])) {
        const float dx = io.MousePos.x - io.MouseClickedPos[button].x;
        const float dy = io.MousePos.y - io.MouseClickedPos[button].y;
        if (dx * dx + dy * dy >= thresh_sq)
            return true;
    }
    return false;
}

ImGuiUiBackend::ImGuiUiBackend(
    const UiLookColors& look,
    ImVec2 panel_min,
    ImVec2 panel_max,
    std::vector<UiWidgetRect>& widgets,
    std::string panel_id,
    UiSceneProvider* scene_provider)
    : look_(look),
      panel_min_(panel_min),
      panel_max_(panel_max),
      widgets_(widgets),
      panel_id_(std::move(panel_id)),
      scene_provider_(scene_provider) {}

ImGuiUiBackend::~ImGuiUiBackend() {
    scene_abort();
    vector_surface_.unwind();
}

void ImGuiUiBackend::before_item() {
    finish_open_canvas_for_imgui();
    if (manual_same_line_pending_) {
        manual_same_line_pending_ = false;
        if (!flow_stack_.empty())
            ++flow_stack_.back().item_count;
        return;
    }
    if (!flow_stack_.empty() && flow_stack_.back().is_row) {
        if (flow_stack_.back().item_count > 0)
            ImGui::SameLine();
        ++flow_stack_.back().item_count;
    }
}

void ImGuiUiBackend::record_last_item(const char* kind, const std::string& label) {
    const ImVec2 rmin = ImGui::GetItemRectMin();
    const ImVec2 rmax = ImGui::GetItemRectMax();
    record_rect_item(kind, label, rmin, rmax);
}

void ImGuiUiBackend::record_rect_item(const char* kind, const std::string& label, ImVec2 rmin, ImVec2 rmax) {
    widgets_.push_back(UiWidgetRect{
        kind,
        label,
        {rmin.x, rmin.y, rmax.x - rmin.x, rmax.y - rmin.y},
    });
}

namespace {

bool is_all_whitespace(std::string_view s) {
    for (unsigned char c : s) {
        if (!std::isspace(c))
            return false;
    }
    return true;
}

std::string sanitize_text_label(std::string_view s) {
    std::string out;
    out.reserve(std::min<std::size_t>(s.size(), 52));
    bool prev_space = true;
    for (unsigned char c : s) {
        if (std::isspace(c)) {
            if (!prev_space && out.size() < 48) {
                out.push_back(' ');
                prev_space = true;
            }
            continue;
        }
        if (out.size() >= 48) {
            out += "...";
            return out;
        }
        out.push_back(static_cast<char>(c));
        prev_space = false;
    }
    while (!out.empty() && out.back() == ' ')
        out.pop_back();
    return out;
}

void push_unique_capped(std::vector<std::string>& dst, std::string msg, std::size_t cap = 64) {
    if (msg.empty() || dst.size() >= cap)
        return;
    if (std::find(dst.begin(), dst.end(), msg) == dst.end())
        dst.push_back(std::move(msg));
}

}  // namespace

void ImGuiUiBackend::record_text_item(
    std::string_view text,
    float x0,
    float y0,
    float x1,
    float y1,
    ImVec2 clip_min,
    ImVec2 clip_max,
    int region_id,
    bool check_vertical_clip,
    bool allow_outside_viewport) {
    if (text.empty() || is_all_whitespace(text))
        return;
    if (!std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) || !std::isfinite(y1))
        return;
    if (x1 < x0)
        std::swap(x0, x1);
    if (y1 < y0)
        std::swap(y0, y1);
    if ((x1 - x0) <= 1.0f || (y1 - y0) <= 1.0f)
        return;
    if (text_items_.size() >= 2048)
        return;
    UiTextItem item;
    item.text = sanitize_text_label(text);
    if (item.text.empty())
        return;
    item.x0 = x0;
    item.y0 = y0;
    item.x1 = x1;
    item.y1 = y1;
    item.clip_x0 = clip_min.x;
    item.clip_y0 = clip_min.y;
    item.clip_x1 = clip_max.x;
    item.clip_y1 = clip_max.y;
    item.region_id = region_id;
    item.check_vertical_clip = check_vertical_clip;
    item.allow_outside_viewport = allow_outside_viewport;
    text_items_.push_back(std::move(item));
}

void ImGuiUiBackend::analyze_text_layout(
    std::vector<std::string>& clipped_out,
    std::vector<std::string>& overlap_out) const {
    const float clip_tol = static_cast<float>(limits::kLintTextClipTolerancePx);
    const float overlap_min = static_cast<float>(limits::kLintTextOverlapRatioMin);
    constexpr float kOverlapInsetPx = 1.5f;

    auto is_outside_viewport = [](const UiTextItem& item) -> bool {
        if (!item.allow_outside_viewport)
            return false;
        if (item.clip_x1 <= item.clip_x0 || item.clip_y1 <= item.clip_y0)
            return true;
        return item.x1 <= item.clip_x0 || item.x0 >= item.clip_x1 ||
               item.y1 <= item.clip_y0 || item.y0 >= item.clip_y1;
    };

    // 1. Clipped text check.
    for (const UiTextItem& item : text_items_) {
        if ((item.x1 - item.x0) <= 1.0f || (item.y1 - item.y0) <= 1.0f)
            continue;
        if (item.clip_x1 <= item.clip_x0 || item.clip_y1 <= item.clip_y0)
            continue;
        if (is_outside_viewport(item))
            continue;
        const float left_over = item.clip_x0 - item.x0;
        const float right_over = item.x1 - item.clip_x1;
        const float top_over = item.check_vertical_clip ? (item.clip_y0 - item.y0) : 0.0f;
        const float bottom_over = item.check_vertical_clip ? (item.y1 - item.clip_y1) : 0.0f;

        float best = left_over;
        const char* edge = "left";
        if (right_over > best) {
            best = right_over;
            edge = "right";
        }
        if (top_over > best) {
            best = top_over;
            edge = "top";
        }
        if (bottom_over > best) {
            best = bottom_over;
            edge = "bottom";
        }
        if (best > clip_tol) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "\"%s\" extends %.1f px past %s edge", item.text.c_str(), best, edge);
            push_unique_capped(clipped_out, buf);
        }
    }

    // 2. Overlapping text check within the same region.
    const std::size_t n = text_items_.size();
    for (std::size_t i = 0; i < n; ++i) {
        const UiTextItem& a = text_items_[i];
        if (is_outside_viewport(a))
            continue;
        const float ax0 = a.x0 + kOverlapInsetPx;
        const float ay0 = a.y0 + kOverlapInsetPx;
        const float ax1 = a.x1 - kOverlapInsetPx;
        const float ay1 = a.y1 - kOverlapInsetPx;
        const float aw = ax1 - ax0;
        const float ah = ay1 - ay0;
        if (aw <= 1.0f || ah <= 1.0f)
            continue;
        const float area_a = aw * ah;

        for (std::size_t j = i + 1; j < n; ++j) {
            const UiTextItem& b = text_items_[j];
            if (is_outside_viewport(b))
                continue;
            if (a.region_id != b.region_id)
                continue;
            // Skip drop-shadow / faux-outline duplicate draws of identical text within 2 px.
            if (a.text == b.text &&
                std::fabs(a.x0 - b.x0) <= 2.0f &&
                std::fabs(a.y0 - b.y0) <= 2.0f) {
                continue;
            }
            const float bx0 = b.x0 + kOverlapInsetPx;
            const float by0 = b.y0 + kOverlapInsetPx;
            const float bx1 = b.x1 - kOverlapInsetPx;
            const float by1 = b.y1 - kOverlapInsetPx;
            const float bw = bx1 - bx0;
            const float bh = by1 - by0;
            if (bw <= 1.0f || bh <= 1.0f)
                continue;

            const float ix0 = std::max(ax0, bx0);
            const float iy0 = std::max(ay0, by0);
            const float ix1 = std::min(ax1, bx1);
            const float iy1 = std::min(ay1, by1);
            if (ix1 <= ix0 || iy1 <= iy0)
                continue;

            const float inter_area = (ix1 - ix0) * (iy1 - iy0);
            const float min_area = std::min(area_a, bw * bh);
            if (min_area > 0.0f && (inter_area / min_area) >= overlap_min) {
                push_unique_capped(overlap_out, "\"" + a.text + "\" overlaps \"" + b.text + "\"");
            }
        }
    }
}

UiCanvasInput ImGuiUiBackend::capture_last_item_canvas_input(ImVec2 rmin, ImVec2 /*rmax*/) const {
    const bool hovered = ImGui::IsItemHovered();
    const bool active = ImGui::IsItemActive();
    const bool activated = ImGui::IsItemActivated();
    const bool deactivated = ImGui::IsItemDeactivated();
    const bool owns_wheel_y = ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
    const bool owns_wheel_x = ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelX);

    const ImGuiIO& io = ImGui::GetIO();
    const bool valid_mouse = ImGui::IsMousePosValid(&io.MousePos);

    UiCanvasInput inp;
    inp.hovered = hovered;
    inp.active = active;
    inp.x = valid_mouse ? (io.MousePos.x - rmin.x) : 0.0f;
    inp.y = valid_mouse ? (io.MousePos.y - rmin.y) : 0.0f;
    inp.dx = (hovered || active || deactivated) ? io.MouseDelta.x : 0.0f;
    inp.dy = (hovered || active || deactivated) ? io.MouseDelta.y : 0.0f;

    if (active || deactivated) {
        ImGuiMouseButton btn = ImGuiMouseButton_Left;
        if (active) {
            if (ImGui::IsMouseDown(ImGuiMouseButton_Left))
                btn = ImGuiMouseButton_Left;
            else if (ImGui::IsMouseDown(ImGuiMouseButton_Right))
                btn = ImGuiMouseButton_Right;
            else if (ImGui::IsMouseDown(ImGuiMouseButton_Middle))
                btn = ImGuiMouseButton_Middle;
        } else {
            if (ImGui::IsMouseReleased(ImGuiMouseButton_Left))
                btn = ImGuiMouseButton_Left;
            else if (ImGui::IsMouseReleased(ImGuiMouseButton_Right))
                btn = ImGuiMouseButton_Right;
            else if (ImGui::IsMouseReleased(ImGuiMouseButton_Middle))
                btn = ImGuiMouseButton_Middle;
        }
        if (ImGui::IsMousePosValid(&io.MouseClickedPos[btn])) {
            inp.origin_x = io.MouseClickedPos[btn].x - rmin.x;
            inp.origin_y = io.MouseClickedPos[btn].y - rmin.y;
            if (valid_mouse) {
                inp.drag_x = io.MousePos.x - io.MouseClickedPos[btn].x;
                inp.drag_y = io.MousePos.y - io.MouseClickedPos[btn].y;
            }
        } else {
            inp.origin_x = inp.x;
            inp.origin_y = inp.y;
        }
    } else {
        inp.origin_x = inp.x;
        inp.origin_y = inp.y;
    }

    inp.wheel = (owns_wheel_y && (hovered || active)) ? io.MouseWheel : 0.0f;
    inp.wheel_x = (owns_wheel_x && (hovered || active)) ? io.MouseWheelH : 0.0f;

    inp.down.left = (hovered || active) && ImGui::IsMouseDown(ImGuiMouseButton_Left);
    inp.down.right = (hovered || active) && ImGui::IsMouseDown(ImGuiMouseButton_Right);
    inp.down.middle = (hovered || active) && ImGui::IsMouseDown(ImGuiMouseButton_Middle);

    const bool press_focus = hovered || active || activated;
    inp.pressed.left = press_focus && ImGui::IsMouseClicked(ImGuiMouseButton_Left);
    inp.pressed.right = press_focus && ImGui::IsMouseClicked(ImGuiMouseButton_Right);
    inp.pressed.middle = press_focus && ImGui::IsMouseClicked(ImGuiMouseButton_Middle);

    inp.dragging = inp.down.left &&
        (inp.active || (inp.drag_x * inp.drag_x + inp.drag_y * inp.drag_y) > 0.0f);

    auto is_clicked = [&](ImGuiMouseButton btn) -> bool {
        return deactivated && hovered && ImGui::IsMouseReleased(btn) &&
               !imgui_mouse_dragged_before_release(io, btn);
    };
    inp.clicked.left = is_clicked(ImGuiMouseButton_Left);
    inp.clicked.right = is_clicked(ImGuiMouseButton_Right);
    inp.clicked.middle = is_clicked(ImGuiMouseButton_Middle);

    inp.double_clicked.left = hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);
    inp.double_clicked.right = hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Right);
    inp.double_clicked.middle = hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Middle);

    inp.released.left = (deactivated || hovered) && ImGui::IsMouseReleased(ImGuiMouseButton_Left);
    inp.released.right = (deactivated || hovered) && ImGui::IsMouseReleased(ImGuiMouseButton_Right);
    inp.released.middle = (deactivated || hovered) && ImGui::IsMouseReleased(ImGuiMouseButton_Middle);

    inp.mods.ctrl = (io.KeyMods & ImGuiMod_Ctrl) != 0;
    inp.mods.shift = (io.KeyMods & ImGuiMod_Shift) != 0;
    inp.mods.alt = (io.KeyMods & ImGuiMod_Alt) != 0;
    inp.mods.super = (io.KeyMods & ImGuiMod_Super) != 0;
    return inp;
}

void ImGuiUiBackend::draw_rgba_image(
    ImDrawList* dl,
    ImVec2 clip_min,
    ImVec2 clip_max,
    ImVec2 rmin,
    ImVec2 rmax,
    int img_w,
    int img_h,
    const std::uint32_t* rgba_pixels,
    bool border) const {
    if (!dl || !rgba_pixels || img_w <= 0 || img_h <= 0)
        return;
    if (clip_max.x <= clip_min.x || clip_max.y <= clip_min.y)
        return;
    const float disp_w = rmax.x - rmin.x;
    const float disp_h = rmax.y - rmin.y;
    if (disp_w <= 0.0f || disp_h <= 0.0f)
        return;

    const float cw = disp_w / static_cast<float>(img_w);
    const float ch = disp_h / static_cast<float>(img_h);

    dl->PushClipRect(clip_min, clip_max, true);
    for (int r = 0; r < img_h; ++r) {
        const float y0 = std::round(rmin.y + static_cast<float>(r) * ch);
        const float y1 = std::round(rmin.y + static_cast<float>(r + 1) * ch);
        if (y1 <= y0)
            continue;
        const std::uint32_t* row =
            rgba_pixels + static_cast<std::size_t>(r) * static_cast<std::size_t>(img_w);
        int c = 0;
        while (c < img_w) {
            const std::uint32_t col = row[c];
            int c_end = c + 1;
            while (c_end < img_w && row[c_end] == col)
                ++c_end;
            if ((col & 0xff000000u) != 0u) {
                const float x0 = std::round(rmin.x + static_cast<float>(c) * cw);
                const float x1 = std::round(rmin.x + static_cast<float>(c_end) * cw);
                if (x1 > x0)
                    dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1), static_cast<ImU32>(col));
            }
            c = c_end;
        }
    }
    if (border) {
        const ImU32 rule_col = look_.rule ? look_.rule : sternbild::col::rule;
        dl->AddRect(rmin, rmax, rule_col, 0.0f, 1.0f);
    }
    dl->PopClipRect();
}

UiLookColors sternbild_ui_look() {
    UiLookColors l;
    l.ui_font = sternbild::fonts().ui;
    l.mono_font = sternbild::fonts().mono;
    l.ui_size = sternbild::font_size::ui;
    l.small_size = sternbild::font_size::ui_small;
    l.mono_size = sternbild::font_size::ui_small;
    l.text_scale = 1.0f;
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
    l.flat_point = sternbild::col::flat_point;
    return l;
}

void draw_ui_error_card(
    ImVec2 rect_min,
    ImVec2 rect_max,
    const UiDiagnostic& diag,
    const UiLookColors& look,
    std::string_view heading) {
    const float w = rect_max.x - rect_min.x;
    const float h = rect_max.y - rect_min.y;
    if (w <= 1.0f || h <= 1.0f)
        return;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (!dl)
        return;

    const ImU32 ground = look.ground ? look.ground : sternbild::col::ground;
    const ImU32 plate = look.plate ? look.plate : sternbild::col::plate;
    const ImU32 secondary = look.secondary ? look.secondary : sternbild::col::secondary;

    ImFont* ui_font = font_or_current(look.ui_font);
    ImFont* mono_font = font_or_current(look.mono_font);
    const float ui_size = look.ui_size > 0.0f ? look.ui_size : 15.0f;
    const float small_size = look.small_size > 0.0f ? look.small_size : 13.0f;
    const float mono_size = look.mono_size > 0.0f ? look.mono_size : 13.0f;

    dl->PushClipRect(rect_min, rect_max, true);
    dl->AddRectFilled(rect_min, rect_max, ground);

    const std::string heading_str = heading.empty() ? std::string("UI piece error") : std::string(heading);
    std::string meta_str = diag.code.empty() ? std::string(caliper_codes::kProgramUiError) : diag.code;
    if (diag.line > 0) {
        meta_str += "  line " + std::to_string(diag.line);
        if (diag.column > 0)
            meta_str += ":" + std::to_string(diag.column);
    }

    const float outer_inset = std::min(16.0f, std::min(w, h) * 0.1f);
    const float max_card_w = std::max(32.0f, std::min(w - 2.0f * outer_inset, 480.0f));
    const float pad_x = 14.0f;
    const float pad_y = 12.0f;
    const float accent_h = 4.0f;
    const float inner_w = std::max(16.0f, max_card_w - 2.0f * pad_x);

    const ImVec2 head_sz = ui_font->CalcTextSizeA(ui_size, FLT_MAX, inner_w, heading_str.c_str());
    const ImVec2 meta_sz = mono_font->CalcTextSizeA(mono_size, FLT_MAX, inner_w, meta_str.c_str());
    const ImVec2 msg_sz = diag.message.empty()
        ? ImVec2(0.0f, 0.0f)
        : ui_font->CalcTextSizeA(small_size, FLT_MAX, inner_w, diag.message.c_str());

    const float gap1 = 6.0f;
    const float gap2 = diag.message.empty() ? 0.0f : 8.0f;
    const float card_w = std::min(
        w - 2.0f * outer_inset,
        std::ceil(std::max({head_sz.x, meta_sz.x, std::min(msg_sz.x, inner_w), 180.0f})) + 2.0f * pad_x + 2.0f);
    const float wrap_w_est = std::max(16.0f, std::round(card_w) - 2.0f * pad_x);
    const ImVec2 msg_sz_final = diag.message.empty()
        ? ImVec2(0.0f, 0.0f)
        : ui_font->CalcTextSizeA(small_size, FLT_MAX, wrap_w_est, diag.message.c_str());
    const float content_h = head_sz.y + gap1 + meta_sz.y + gap2 + std::min(msg_sz_final.y, small_size * 8.0f);
    const float card_h = std::min(
        h - 2.0f * outer_inset,
        std::ceil(accent_h + 2.0f * pad_y + content_h));

    const float card_x = std::round(rect_min.x + std::max(outer_inset, (w - card_w) * 0.5f));
    const float card_y = std::round(rect_min.y + std::max(outer_inset, (h - card_h) * 0.5f));
    const ImVec2 card_min(card_x, card_y);
    const ImVec2 card_max(std::min(rect_max.x - 1.0f, card_x + std::round(card_w)),
                          std::min(rect_max.y - 1.0f, card_y + std::round(card_h)));

    dl->AddRectFilled(card_min, card_max, plate);
    dl->AddRectFilled(
        card_min,
        ImVec2(card_max.x, std::min(card_max.y, card_min.y + accent_h)),
        sternbild::col::status_error);
    dl->AddRect(card_min, card_max, sternbild::col::status_error, 0.0f, 1.0f);

    const float text_x = card_min.x + pad_x;
    const float wrap_w = std::max(16.0f, (card_max.x - card_min.x) - 2.0f * pad_x);
    float y = card_min.y + accent_h + pad_y;

    dl->AddText(ui_font, ui_size, ImVec2(text_x, y), sternbild::col::error_text,
                heading_str.c_str(), heading_str.c_str() + heading_str.size(), wrap_w);
    y += head_sz.y + gap1;

    dl->AddText(mono_font, mono_size, ImVec2(text_x, y), sternbild::col::error_text,
                meta_str.c_str(), meta_str.c_str() + meta_str.size(), wrap_w);
    y += meta_sz.y + gap2;

    if (!diag.message.empty() && y < card_max.y - 4.0f) {
        dl->PushClipRect(ImVec2(text_x, y), ImVec2(card_max.x - pad_x, card_max.y - 4.0f), true);
        dl->AddText(ui_font, small_size, ImVec2(text_x, y), secondary,
                    diag.message.c_str(), diag.message.c_str() + diag.message.size(), wrap_w);
        dl->PopClipRect();
    }

    dl->PopClipRect();
}

bool draw_ui_foreign_review_card(
    ImVec2 rect_min,
    ImVec2 rect_max,
    const UiForeignReviewInfo& info,
    const UiLookColors& look,
    std::vector<UiWidgetRect>* widgets_out) {
    const float w = rect_max.x - rect_min.x;
    const float h = rect_max.y - rect_min.y;
    if (w <= 1.0f || h <= 1.0f)
        return false;

    const ImU32 ground = look.ground ? look.ground : sternbild::col::ground;
    const ImU32 deep = look.deep ? look.deep : sternbild::col::deep;
    const ImU32 plate = look.plate ? look.plate : sternbild::col::plate;
    const ImU32 plate_hover = look.plate_hover ? look.plate_hover : sternbild::col::plate_hover;
    const ImU32 rule_faint = look.rule_faint ? look.rule_faint : sternbild::col::rule_faint;
    const ImU32 text_col = look.text ? look.text : sternbild::col::parchment;
    const ImU32 secondary = look.secondary ? look.secondary : sternbild::col::secondary;
    const ImU32 faint = look.faint ? look.faint : sternbild::col::faint;
    const ImU32 accent = look.accent ? look.accent : sternbild::col::bronze;

    const float ui_size = look.ui_size > 0.0f ? look.ui_size : 15.0f;
    const float small_size = look.small_size > 0.0f ? look.small_size : 13.0f;
    const float mono_size = look.mono_size > 0.0f ? look.mono_size : 13.0f;

    const float outer_inset = std::min(12.0f, std::min(w, h) * 0.06f);
    const float avail_w = std::max(16.0f, w - 2.0f * outer_inset);
    const float avail_h = std::max(16.0f, h - 2.0f * outer_inset);
    const float card_w = std::floor(std::min(avail_w, 680.0f));
    const float card_h = std::floor(info.source_preview.empty() ? std::min(avail_h, 240.0f) : avail_h);
    const float card_x = std::floor(rect_min.x + std::max(outer_inset, (w - card_w) * 0.5f));
    const float card_y = std::floor(rect_min.y + std::max(outer_inset, (h - card_h) * 0.5f));
    const ImVec2 card_min(card_x, card_y);
    const ImVec2 card_max(
        std::min(rect_max.x - 1.0f, card_x + card_w),
        std::min(rect_max.y - 1.0f, card_y + card_h));
    const float accent_h = 3.0f;

    bool approved = false;

    ImGui::PushID(info.program_id.empty() ? "##foreign_review" : info.program_id.c_str());
    ImGui::SetCursorScreenPos(rect_min);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ground);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);

    if (ImGui::BeginChild(
            "##foreign_review_bg",
            ImVec2(w, h),
            ImGuiChildFlags_None,
            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
        if (ImDrawList* bg_dl = ImGui::GetWindowDrawList()) {
            bg_dl->AddRectFilled(card_min, card_max, plate);
            bg_dl->AddRectFilled(
                card_min,
                ImVec2(card_max.x, std::min(card_max.y, card_min.y + accent_h)),
                accent);
            bg_dl->AddRect(card_min, card_max, accent, 0.0f, 1.0f);
        }

        const ImVec2 body_pos(card_min.x, std::min(card_max.y, card_min.y + accent_h));
        const ImVec2 body_size(
            std::max(1.0f, card_max.x - card_min.x),
            std::max(1.0f, card_max.y - body_pos.y));
        ImGui::SetCursorScreenPos(body_pos);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 10.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 5.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);

        if (ImGui::BeginChild(
                "##foreign_review_body",
                body_size,
                ImGuiChildFlags_AlwaysUseWindowPadding,
                ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoScrollbar |
                    ImGuiWindowFlags_NoScrollWithMouse)) {
            if (look.ui_font)
                ImGui::PushFont(look.ui_font, ui_size);
            ImGui::PushStyleColor(ImGuiCol_Text, accent);
            ImGui::TextUnformatted("Foreign piece requires review");
            ImGui::PopStyleColor();

            std::string title_line = info.program_id;
            if (!info.piece_pin.empty()) {
                if (!title_line.empty())
                    title_line += "  \xC2\xB7  ";
                title_line += info.piece_pin;
            }
            if (!info.piece_from.empty())
                title_line += " (" + info.piece_from + ")";
            if (!title_line.empty()) {
                ImGui::PushStyleColor(ImGuiCol_Text, text_col);
                ImGui::TextUnformatted(title_line.data(), title_line.data() + title_line.size());
                ImGui::PopStyleColor();
            }
            if (look.ui_font)
                ImGui::PopFont();

            if (look.mono_font)
                ImGui::PushFont(look.mono_font, mono_size);
            ImGui::PushStyleColor(ImGuiCol_Text, secondary);

            const std::string origin_line =
                "from: " + (info.origin.empty() ? std::string("foreign blueprint") : info.origin);
            ImGui::TextUnformatted(origin_line.data(), origin_line.data() + origin_line.size());

            if (!info.piece_hash.empty()) {
                ImGui::TextUnformatted(
                    info.piece_hash.data(),
                    info.piece_hash.data() + info.piece_hash.size());
            }

            std::string limits_line = info.limits_summary;
            if (limits_line.empty()) {
                char lbuf[128];
                std::snprintf(
                    lbuf,
                    sizeof lbuf,
                    "frame_ms <= %.1f ms, memory <= 8 MiB, steps <= 100,000",
                    info.frame_ms);
                limits_line = lbuf;
            }
            ImGui::TextUnformatted(limits_line.data(), limits_line.data() + limits_line.size());

            ImGui::PopStyleColor();
            if (look.mono_font)
                ImGui::PopFont();

            ImGui::Spacing();

            const float footer_h = info.allow_approve
                ? (std::max(ui_size + 10.0f, ImGui::GetFrameHeight()) + 10.0f)
                : (small_size + 14.0f);

            if (!info.source_preview.empty()) {
                const float src_h = ImGui::GetContentRegionAvail().y - footer_h;
                if (src_h >= mono_size * 2.5f) {
                    ImGui::PushStyleColor(ImGuiCol_ChildBg, deep);
                    ImGui::PushStyleColor(ImGuiCol_Border, rule_faint);
                    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 0.0f);
                    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.0f);
                    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 6.0f));
                    if (ImGui::BeginChild(
                            "##foreign_piece_src",
                            ImVec2(-1.0f, src_h),
                            ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding,
                            ImGuiWindowFlags_HorizontalScrollbar)) {
                        if (look.mono_font)
                            ImGui::PushFont(look.mono_font, mono_size);
                        ImGui::PushStyleColor(ImGuiCol_Text, secondary);
                        ImGui::TextUnformatted(
                            info.source_preview.data(),
                            info.source_preview.data() + info.source_preview.size());
                        ImGui::PopStyleColor();
                        if (look.mono_font)
                            ImGui::PopFont();
                    }
                    ImGui::EndChild();
                    ImGui::PopStyleVar(3);
                    ImGui::PopStyleColor(2);
                    ImGui::Spacing();
                }
            }

            if (info.allow_approve) {
                ImGui::PushStyleColor(ImGuiCol_Button, plate);
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, plate_hover);
                ImGui::PushStyleColor(ImGuiCol_ButtonActive, accent);
                ImGui::PushStyleColor(ImGuiCol_Border, accent);
                ImGui::PushStyleColor(ImGuiCol_Text, text_col);
                if (look.ui_font)
                    ImGui::PushFont(look.ui_font, ui_size);
                if (ImGui::Button("Approve piece"))
                    approved = true;
                if (widgets_out) {
                    const ImVec2 bmin = ImGui::GetItemRectMin();
                    const ImVec2 bmax = ImGui::GetItemRectMax();
                    widgets_out->push_back(UiWidgetRect{
                        "button",
                        "Approve piece",
                        {bmin.x, bmin.y, bmax.x - bmin.x, bmax.y - bmin.y},
                    });
                }
                if (look.ui_font)
                    ImGui::PopFont();
                ImGui::PopStyleColor(5);
            } else {
                if (look.ui_font)
                    ImGui::PushFont(look.ui_font, small_size);
                ImGui::PushStyleColor(ImGuiCol_Text, faint);
                ImGui::TextWrapped("Approve this piece in Caliper App to run it.");
                ImGui::PopStyleColor();
                if (look.ui_font)
                    ImGui::PopFont();
            }
        }
        ImGui::EndChild();
        ImGui::PopStyleVar(4);
    }
    ImGui::EndChild();
    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor(1);
    ImGui::PopID();

    return approved;
}

struct UiPanelHost::Impl {
    UiVm vm;
    std::string program_id;
    std::string piece_hash;
    std::string source;
    UiFrameLimits limits;
    UiSceneProvider* scene_provider = nullptr;
    bool has_piece = false;
    bool refused = false;
    UiDiagnostic refusal;
    std::optional<UiForeignReviewInfo> foreign_review;
    std::uint64_t frames = 0;
};

UiPanelHost::UiPanelHost() : impl_(std::make_unique<Impl>()) {}
UiPanelHost::~UiPanelHost() = default;

void UiPanelHost::set_scene_provider(UiSceneProvider* provider) {
    impl_->scene_provider = provider;
}

void UiPanelHost::set_piece(
    std::string program_id,
    std::string piece_hash,
    std::string source,
    const UiFrameLimits& lim) {
    if (impl_->has_piece && !impl_->refused && !impl_->foreign_review.has_value() &&
        impl_->program_id == program_id &&
        impl_->piece_hash == piece_hash &&
        impl_->source == source &&
        limits_equal(impl_->limits, lim)) {
        return;
    }

    impl_->program_id = std::move(program_id);
    impl_->piece_hash = std::move(piece_hash);
    impl_->source = std::move(source);
    impl_->limits = lim;
    impl_->has_piece = true;
    impl_->refused = false;
    impl_->refusal = UiDiagnostic{};
    impl_->foreign_review.reset();
    impl_->frames = 0;
    impl_->vm.load(impl_->source, impl_->limits);
}

void UiPanelHost::set_refused(std::string program_id, UiDiagnostic refusal) {
    impl_->program_id = std::move(program_id);
    impl_->has_piece = false;
    impl_->refused = true;
    impl_->foreign_review.reset();
    impl_->refusal = std::move(refusal);
    if (impl_->refusal.code.empty())
        impl_->refusal.code = caliper_codes::kProgramUiError;
}

void UiPanelHost::set_foreign_review(UiForeignReviewInfo info) {
    impl_->program_id = info.program_id;
    impl_->has_piece = false;
    impl_->refused = true;
    impl_->refusal = UiDiagnostic{};
    impl_->refusal.code = caliper_codes::kProgramNeedsReview;
    impl_->refusal.message = info.piece_pin.empty()
        ? std::string("Foreign UI piece requires review before execution.")
        : ("Foreign piece " + info.piece_pin + " requires review before execution.");
    impl_->foreign_review = std::move(info);
}

UiPanelDrawOutput UiPanelHost::draw(
    ImVec2 content_min,
    ImVec2 content_max,
    const UiFrameInput& input,
    const UiLookColors& look) {
    UiPanelDrawOutput out;
    out.frames = impl_->frames;

    if (impl_->foreign_review.has_value()) {
        const bool clicked = draw_ui_foreign_review_card(
            content_min, content_max, *impl_->foreign_review, look, &out.widgets);
        out.error = impl_->refusal;
        out.error_card = true;
        out.foreign_approved = clicked;
        return out;
    }

    if (impl_->refused) {
        draw_ui_error_card(content_min, content_max, impl_->refusal, look);
        out.error = impl_->refusal;
        out.error_card = true;
        return out;
    }

    if (!impl_->vm.ready()) {
        UiDiagnostic diag = impl_->vm.diagnostic();
        if (diag.ok()) {
            diag.code = caliper_codes::kProgramUiError;
            diag.message = "UI piece is not loaded.";
        }
        draw_ui_error_card(content_min, content_max, diag, look);
        out.error = std::move(diag);
        out.error_card = true;
        out.memory_bytes = impl_->vm.current_memory_bytes();
        return out;
    }

    const ImVec2 size(
        std::max(1.0f, content_max.x - content_min.x),
        std::max(1.0f, content_max.y - content_min.y));

    UiFrameInput frame_input = input;
    if (frame_input.width <= 0.0f)
        frame_input.width = size.x;
    if (frame_input.height <= 0.0f)
        frame_input.height = size.y;

    const auto draw_t0 = std::chrono::steady_clock::now();
    ImGui::SetCursorScreenPos(content_min);

    const caliper_host::UiCheckpoint cp = caliper_host::UiCheckpoint::store();

    ImGui::PushID(impl_->program_id.c_str());
    if (frame_input.flush_padding) {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));
        ImGui::BeginChild(
            "##ui_piece_body",
            size,
            ImGuiChildFlags_None,
            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                ImGuiWindowFlags_NoBackground);
    } else {
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 8.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 6.0f));
        ImGui::BeginChild(
            "##ui_piece_body",
            size,
            ImGuiChildFlags_AlwaysUseWindowPadding,
            ImGuiWindowFlags_NoBackground);
    }

    ImGuiUiBackend backend(
        look,
        content_min,
        content_max,
        out.widgets,
        frame_input.panel_id,
        impl_->scene_provider);
    UiFrameResult res = impl_->vm.frame(frame_input, backend);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - draw_t0)
                                  .count();

    out.steps_used = res.steps_used;
    out.memory_bytes = res.memory_bytes;
    out.widgets_drawn = res.widgets_drawn;
    out.plot_points_drawn = res.plot_points_drawn;
    out.canvas_primitives_drawn = res.canvas_primitives_drawn;
    out.scene_views_drawn = res.scene_views_drawn;
    out.frame_ms = elapsed_ms;
    out.anim_settled = res.anim_settled;
    out.missing_sources = std::move(res.missing_sources);
    out.empty_sources = std::move(res.empty_sources);
    out.nan_sources = std::move(res.nan_sources);

    if (!res.ok()) {
        backend.scene_abort();
        backend.canvas_unwind();
        cp.recover();
        out.widgets.clear();
        out.error = std::move(res.error);
        out.error_card = true;
        draw_ui_error_card(content_min, content_max, out.error, look);
        return out;
    }

    backend.finalize_areas();
    backend.analyze_text_layout(out.clipped_text, out.overlapping_text);

    if (ImGuiWindow* win = ImGui::GetCurrentWindow(); win && win->DC.IsSetPos) {
        ImGui::SetCursorScreenPos(content_min);
        ImGui::Dummy(ImVec2(0.0f, 0.0f));
    }

    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopID();

    ++impl_->frames;
    out.frames = impl_->frames;
    out.state_writes = std::move(res.state_writes);
    out.pick_write = std::move(res.pick_write);
    out.cursor_writes = std::move(res.cursor_writes);
    out.commands = std::move(res.commands);
    out.commands_queued = res.commands_queued;
    return out;
}

const UiDiagnostic& UiPanelHost::diagnostic() const {
    return impl_->refused ? impl_->refusal : impl_->vm.diagnostic();
}

std::uint64_t UiPanelHost::frames_drawn() const {
    return impl_->frames;
}

}  // namespace caliper_ui
