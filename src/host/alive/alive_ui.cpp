#include "alive/alive_ui.h"

#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace caliper_alive {

namespace {

constexpr const char* kEmDash = "\xE2\x80\x94";
constexpr const char* kDotSep = " \xC2\xB7 ";

ImU32 styled_col(ImU32 c) {
    return ImGui::GetColorU32(c);
}

void draw_box_1px(ImDrawList* dl, const ImRect& bb, ImU32 c) {
    const float x0 = std::floor(bb.Min.x);
    const float y0 = std::floor(bb.Min.y);
    const float x1 = std::floor(bb.Max.x);
    const float y1 = std::floor(bb.Max.y);
    if (x1 <= x0 || y1 <= y0) return;
    sternbild::rule_h(dl, x0, x1, y0, c);
    sternbild::rule_h(dl, x0, x1, y1 - 1.0f, c);
    sternbild::rule_v(dl, x0, y0 + 1.0f, y1 - 1.0f, c);
    sternbild::rule_v(dl, x1 - 1.0f, y0 + 1.0f, y1 - 1.0f, c);
}

struct MeasuredText {
    ImFont* font = nullptr;
    float font_size = 0.0f;
    ImVec2 size{0.0f, 0.0f};
};

MeasuredText measure_text(ImFont* face, float base_size, std::string_view text) {
    MeasuredText out;
    ImGui::PushFont(face, base_size);
    out.font = ImGui::GetFont();
    out.font_size = ImGui::GetFontSize();
    if (!text.empty()) {
        out.size = ImGui::CalcTextSize(text.data(), text.data() + text.size(), false);
    } else {
        out.size = ImVec2(0.0f, out.font_size);
    }
    ImGui::PopFont();
    return out;
}

void draw_text_sv(ImDrawList* dl,
                  ImFont* font,
                  float font_size,
                  ImVec2 pos,
                  ImU32 color,
                  std::string_view text) {
    if (!dl || text.empty()) return;
    dl->AddText(font,
                font_size,
                ImVec2(std::floor(pos.x), std::floor(pos.y)),
                styled_col(color),
                text.data(),
                text.data() + text.size());
}

void draw_tooltip_text(std::string_view text, ImU32 text_color, bool mono) {
    if (text.empty() || !ImGui::BeginItemTooltip()) return;
    ImFont* face = mono ? sternbild::fonts().mono : sternbild::fonts().ui;
    ImGui::PushFont(face, sternbild::font_size::ui_small);
    ImGui::PushStyleColor(ImGuiCol_Text, text_color);
    ImGui::TextUnformatted(text.data(), text.data() + text.size());
    ImGui::PopStyleColor();
    ImGui::PopFont();
    ImGui::EndTooltip();
}

struct RolePalette {
    ImU32 fill = sternbild::col::plate;
    ImU32 border = sternbild::col::rule;
    ImU32 mark = sternbild::col::secondary;
    ImU32 text = sternbild::col::parchment;
    bool filled_mark = false;
};

RolePalette agent_role_palette(AgentActivityKind kind) {
    switch (kind) {
        case AgentActivityKind::waiting_approval:
            return {sternbild::col::plate,
                    sternbild::col::primary_action,
                    sternbild::col::primary_action,
                    sternbild::col::parchment,
                    true};
        case AgentActivityKind::running_command:
        case AgentActivityKind::running_tool:
            return {sternbild::col::plate,
                    sternbild::col::live_mark,
                    sternbild::col::live_mark,
                    sternbild::col::parchment,
                    true};
        case AgentActivityKind::thinking:
        case AgentActivityKind::writing_reply:
        case AgentActivityKind::working:
        case AgentActivityKind::starting:
        case AgentActivityKind::cancelling:
            return {sternbild::col::plate,
                    sternbild::col::caliper_teal_rule,
                    sternbild::col::live_mark,
                    sternbild::col::parchment,
                    true};
        case AgentActivityKind::stalled:
        case AgentActivityKind::needs_login:
            return {sternbild::col::plate,
                    sternbild::col::warning,
                    sternbild::col::warning,
                    sternbild::col::warning,
                    true};
        case AgentActivityKind::failed:
            return {sternbild::col::plate,
                    sternbild::col::status_error,
                    sternbild::col::status_error,
                    sternbild::col::error_text,
                    true};
        case AgentActivityKind::idle:
        case AgentActivityKind::exited:
        case AgentActivityKind::none:
        default:
            return {sternbild::col::ground,
                    sternbild::col::rule_faint,
                    sternbild::col::secondary,
                    sternbild::col::secondary,
                    false};
    }
}

RolePalette connection_role_palette(ConnectionRouteState state) {
    switch (state) {
        case ConnectionRouteState::live:
            return {sternbild::col::plate,
                    sternbild::col::live_mark,
                    sternbild::col::live_mark,
                    sternbild::col::parchment,
                    true};
        case ConnectionRouteState::local:
            return {sternbild::col::plate,
                    sternbild::col::rule,
                    sternbild::col::live_mark,
                    sternbild::col::parchment,
                    true};
        case ConnectionRouteState::starting:
            return {sternbild::col::plate,
                    sternbild::col::caliper_teal_rule,
                    sternbild::col::live_mark,
                    sternbild::col::parchment,
                    false};
        case ConnectionRouteState::reconnecting:
            return {sternbild::col::plate,
                    sternbild::col::warning,
                    sternbild::col::warning,
                    sternbild::col::warning,
                    true};
        case ConnectionRouteState::ended:
            return {sternbild::col::ground,
                    sternbild::col::rule_faint,
                    sternbild::col::secondary,
                    sternbild::col::secondary,
                    false};
        case ConnectionRouteState::disconnected:
        default:
            return {sternbild::col::ground,
                    sternbild::col::rule_faint,
                    sternbild::col::faint,
                    sternbild::col::secondary,
                    false};
    }
}

ImRect draw_square_status_plate(const char* id_salt,
                                std::string_view label_text,
                                std::string_view tooltip_text,
                                const RolePalette& palette,
                                bool mono_label) {
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (!window || window->SkipItems) return ImRect();

    const float scale = ui_scale();
    ImFont* face = mono_label ? sternbild::fonts().mono : sternbild::fonts().ui;
    const MeasuredText mt = measure_text(face, sternbild::font_size::ui_small, label_text);

    const float pad_x = std::round(8.0f * scale);
    const float diamond_half = std::max(2.5f, std::round(3.5f * scale));
    const float mark_slot = std::round(diamond_half * 2.0f);
    const float gap = std::round(6.0f * scale);
    const float height = std::floor(std::max(mt.size.y + std::round(5.0f * scale), std::round(18.0f * scale)));
    const float width = std::ceil(pad_x + mark_slot + gap + mt.size.x + pad_x);
    const float text_offset_y = std::floor((height - mt.size.y) * 0.5f);
    const float drop = std::max(0.0f, window->DC.CurrLineTextBaseOffset - text_offset_y);

    float y_pos = std::floor(window->DC.CursorPos.y + drop);
    const float win_bottom = window->Pos.y + window->Size.y;
    if (window->Size.y <= sternbild::metric::status_bar + 4.0f && y_pos + height > win_bottom - 1.0f) {
        y_pos = std::floor(window->Pos.y + 1.0f + std::max(0.0f, (window->Size.y - 1.0f - height) * 0.5f));
    }
    const ImVec2 pos(std::floor(window->DC.CursorPos.x), y_pos);
    const ImRect bb(pos, ImVec2(pos.x + width, pos.y + height));

    ImGui::ItemSize(ImVec2(width, height + drop), text_offset_y + drop);
    ImGui::PushID((id_salt && id_salt[0] != '\0') ? id_salt : "##alive_status_plate");
    const ImGuiID item_id = window->GetID("##alive_status_plate");
    ImGui::PopID();
    if (!ImGui::ItemAdd(bb, item_id)) return bb;

    ImDrawList* dl = window->DrawList;
    dl->AddRectFilled(bb.Min, bb.Max, styled_col(palette.fill));
    draw_box_1px(dl, bb, styled_col(palette.border));

    const ImVec2 centre(std::floor(bb.Min.x + pad_x + diamond_half) + 0.5f,
                        std::floor((bb.Min.y + bb.Max.y) * 0.5f) + 0.5f);
    sternbild::diamond(dl, centre, diamond_half, styled_col(palette.mark), palette.filled_mark);

    const ImVec2 text_pos(bb.Min.x + pad_x + mark_slot + gap, bb.Min.y + text_offset_y);
    draw_text_sv(dl, mt.font, mt.font_size, text_pos, palette.text, label_text);

    if (!tooltip_text.empty()) {
        draw_tooltip_text(tooltip_text, sternbild::col::parchment, false);
    }
    return bb;
}

struct FreshnessSegments {
    std::string step_part;
    std::string age_suffix;
    bool highlight_step = false;
};

FreshnessSegments build_freshness_segments(const ViewFreshness& fresh) {
    FreshnessSegments segs;
    if (!fresh.step_text.empty()) {
        segs.step_part = fresh.step_text;
    } else if (fresh.step != kStampAbsent) {
        segs.step_part = "step " + std::to_string(fresh.step);
    } else if (!fresh.is_behind && !fresh.header_text.empty()) {
        segs.step_part = fresh.header_text;
    }

    if (fresh.is_behind) {
        segs.highlight_step = !segs.step_part.empty();
        if (!fresh.age_text.empty()) {
            if (!segs.step_part.empty()) {
                segs.age_suffix = std::string(kDotSep) + fresh.age_text;
            } else {
                segs.age_suffix = fresh.age_text;
            }
        }
    }
    return segs;
}

struct LaunchBarStatusVisual {
    ImU32 mark_col = sternbild::col::secondary;
    bool mark_filled = false;
    bool any_failed = false;
};

LaunchBarStatusVisual launch_bar_status_visual(const LaunchLog& log) {
    LaunchBarStatusVisual out;
    bool any_active = false;
    for (const LaunchStageEntry& entry : log.stages()) {
        if (entry.state == LaunchStageState::failed) out.any_failed = true;
        if (entry.state == LaunchStageState::active) any_active = true;
    }
    if (out.any_failed) {
        out.mark_col = sternbild::col::status_error;
        out.mark_filled = true;
    } else if (log.first_launch_scan_active()) {
        out.mark_col = sternbild::col::warning;
        out.mark_filled = true;
    } else if (log.complete() || any_active) {
        out.mark_col = sternbild::col::live_mark;
        out.mark_filled = true;
    }
    return out;
}

void draw_launch_bar_contents(ImDrawList* dl,
                              ImGuiWindow* window,
                              const ImRect& bar_bb,
                              LaunchLog& log,
                              std::int64_t now_ns,
                              float scale,
                              ImRect* out_details_button) {
    const float pad_x = std::round(10.0f * scale);
    const float bar_h = bar_bb.GetHeight();

    // Name-only "Details" button on the right edge of the summary bar (zero shortcut text).
    const std::string_view btn_label = "Details";
    const MeasuredText btn_mt = measure_text(sternbild::fonts().ui, sternbild::font_size::ui_small, btn_label);
    const float btn_pad_x = std::round(8.0f * scale);
    const float btn_h = std::floor(std::min(bar_h - std::round(6.0f * scale),
                                            std::max(btn_mt.size.y + std::round(4.0f * scale),
                                                     std::round(18.0f * scale))));
    const float btn_w = std::ceil(btn_mt.size.x + 2.0f * btn_pad_x);
    const ImVec2 btn_min(std::floor(bar_bb.Max.x - pad_x - btn_w),
                         std::floor(bar_bb.Min.y + (bar_h - btn_h) * 0.5f));
    const ImRect btn_bb(btn_min, ImVec2(btn_min.x + btn_w, btn_min.y + btn_h));
    if (out_details_button) *out_details_button = btn_bb;

    ImGui::PushID(&log);
    const ImGuiID btn_id = window->GetID("Details");
    ImGui::PopID();

    bool btn_hovered = false;
    bool btn_held = false;
    if (ImGui::ItemAdd(btn_bb, btn_id)) {
        if (ImGui::ButtonBehavior(btn_bb, btn_id, &btn_hovered, &btn_held)) {
            log.toggle_details();
        }
    }

    dl->AddRectFilled(bar_bb.Min, bar_bb.Max, styled_col(sternbild::col::plate));
    draw_box_1px(dl, bar_bb, styled_col(sternbild::col::rule));

    const LaunchBarStatusVisual vis = launch_bar_status_visual(log);
    const float diamond_half = std::max(3.0f, std::round(3.5f * scale));
    const ImVec2 mark_centre(std::floor(bar_bb.Min.x + pad_x + diamond_half) + 0.5f,
                             std::floor((bar_bb.Min.y + bar_bb.Max.y) * 0.5f) + 0.5f);
    sternbild::diamond(dl, mark_centre, diamond_half, styled_col(vis.mark_col), vis.mark_filled);

    std::string summary = log.one_line_summary(now_ns);
    if (summary.empty()) {
        summary = "Starting Python";
    }
    const MeasuredText sum_mt = measure_text(sternbild::fonts().ui, sternbild::font_size::ui_small, summary);
    const float summary_x = bar_bb.Min.x + pad_x + diamond_half * 2.0f + std::round(8.0f * scale);
    const float summary_max_x = std::max(summary_x, btn_bb.Min.x - std::round(10.0f * scale));
    const float summary_y = std::floor(bar_bb.Min.y + (bar_h - sum_mt.size.y) * 0.5f);
    dl->PushClipRect(ImVec2(summary_x, bar_bb.Min.y + 1.0f),
                     ImVec2(summary_max_x, bar_bb.Max.y - 1.0f),
                     true);
    draw_text_sv(dl,
                 sum_mt.font,
                 sum_mt.font_size,
                 ImVec2(summary_x, summary_y),
                 vis.any_failed ? sternbild::col::error_text : sternbild::col::parchment,
                 summary);
    dl->PopClipRect();

    // Draw the name-only "Details" button.
    const bool details_open_now = log.details_open();
    const ImU32 btn_bg = (btn_held && btn_hovered)
                             ? sternbild::col::parchment
                             : (details_open_now ? sternbild::col::selection_surface
                                                 : (btn_hovered ? sternbild::col::plate_hover : sternbild::col::ground));
    const ImU32 btn_border = details_open_now ? sternbild::col::selection_mark : sternbild::col::rule;
    const ImU32 btn_ink = (btn_held && btn_hovered) ? sternbild::col::deep : sternbild::col::parchment;
    dl->AddRectFilled(btn_bb.Min, btn_bb.Max, styled_col(btn_bg));
    draw_box_1px(dl, btn_bb, styled_col(btn_border));
    draw_text_sv(dl,
                 btn_mt.font,
                 btn_mt.font_size,
                 ImVec2(btn_bb.Min.x + std::floor((btn_w - btn_mt.size.x) * 0.5f),
                        btn_bb.Min.y + std::floor((btn_h - btn_mt.size.y) * 0.5f)),
                 btn_ink,
                 btn_label);
}

float launch_details_dropdown_height(float scale, bool include_summary_header) {
    const float top_hdr_h = std::floor(std::round((include_summary_header ? 28.0f : 24.0f) * scale));
    const float col_hdr_h = std::floor(std::round(20.0f * scale));
    const float row_h = std::floor(std::round(sternbild::metric::row * scale));
    return top_hdr_h + col_hdr_h + static_cast<float>(LaunchLog::kStageCount) * row_h + 2.0f;
}

ImRect draw_launch_details_dropdown_window(const ImVec2& pos,
                                           float box_w,
                                           LaunchLog& log,
                                           std::int64_t now_ns,
                                           float scale,
                                           bool include_summary_header,
                                           ImRect* out_close_button) {
    const float pad_x = std::round(10.0f * scale);
    const float top_hdr_h = std::floor(std::round((include_summary_header ? 28.0f : 24.0f) * scale));
    const float col_hdr_h = std::floor(std::round(20.0f * scale));
    const float row_h = std::floor(std::round(sternbild::metric::row * scale));
    const float total_h = top_hdr_h + col_hdr_h + static_cast<float>(LaunchLog::kStageCount) * row_h + 2.0f;
    const ImVec2 origin(std::floor(pos.x), std::floor(pos.y));
    const ImVec2 size(std::floor(box_w), std::floor(total_h));
    const ImRect panel_bb(origin, ImVec2(origin.x + size.x, origin.y + size.y));

    char win_id[64];
    std::snprintf(win_id, sizeof(win_id), "##alive_launch_details_%p", static_cast<const void*>(&log));

    ImGui::SetNextWindowPos(origin, ImGuiCond_Always);
    ImGui::SetNextWindowSize(size, ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, ImVec2(1.0f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, static_cast<ImU32>(0));

    const ImGuiWindowFlags flags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
        ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoFocusOnAppearing |
        ImGuiWindowFlags_NoScrollWithMouse;

    if (ImGui::Begin(win_id, nullptr, flags)) {
        ImGuiWindow* popup_win = ImGui::GetCurrentWindow();
        ImGui::BringWindowToDisplayFront(popup_win);
        ImDrawList* dl = popup_win->DrawList;

        dl->AddRectFilled(panel_bb.Min, panel_bb.Max, styled_col(sternbild::col::ground));

        // Top header bar inside the floating drop-down with name-only "Close" button.
        const ImRect top_bb(ImVec2(panel_bb.Min.x + 1.0f, panel_bb.Min.y + 1.0f),
                            ImVec2(panel_bb.Max.x - 1.0f, panel_bb.Min.y + 1.0f + top_hdr_h));
        dl->AddRectFilled(top_bb.Min, top_bb.Max, styled_col(sternbild::col::plate));
        sternbild::rule_h(dl, panel_bb.Min.x + 1.0f, panel_bb.Max.x - 1.0f, top_bb.Max.y - 1.0f,
                          styled_col(sternbild::col::rule));

        const std::string_view close_label = "Close";
        const MeasuredText close_mt =
            measure_text(sternbild::fonts().ui, sternbild::font_size::ui_small, close_label);
        const float close_pad_x = std::round(8.0f * scale);
        const float close_h = std::floor(std::min(top_hdr_h - std::round(6.0f * scale),
                                                  std::max(close_mt.size.y + std::round(4.0f * scale),
                                                           std::round(17.0f * scale))));
        const float close_w = std::ceil(close_mt.size.x + 2.0f * close_pad_x);
        const ImVec2 close_min(std::floor(panel_bb.Max.x - pad_x - close_w),
                               std::floor(top_bb.Min.y + (top_hdr_h - 1.0f - close_h) * 0.5f));
        const ImRect close_bb(close_min, ImVec2(close_min.x + close_w, close_min.y + close_h));
        if (out_close_button) *out_close_button = close_bb;

        ImGui::SetCursorScreenPos(close_bb.Min);
        ImGui::ItemSize(close_bb.GetSize(), 0.0f);
        ImGui::PushID(&log);
        const ImGuiID close_id = popup_win->GetID("Close");
        ImGui::PopID();

        bool close_hovered = false;
        bool close_held = false;
        if (ImGui::ItemAdd(close_bb, close_id)) {
            if (ImGui::ButtonBehavior(close_bb, close_id, &close_hovered, &close_held)) {
                log.set_details_open(false);
            }
        }

        const float diamond_half = std::max(3.0f, std::round(3.5f * scale));
        if (include_summary_header) {
            const LaunchBarStatusVisual vis = launch_bar_status_visual(log);
            const ImVec2 mark_centre(std::floor(panel_bb.Min.x + pad_x + diamond_half) + 0.5f,
                                     std::floor((top_bb.Min.y + top_bb.Max.y - 1.0f) * 0.5f) + 0.5f);
            sternbild::diamond(dl, mark_centre, diamond_half, styled_col(vis.mark_col), vis.mark_filled);

            std::string summary = log.one_line_summary(now_ns);
            if (summary.empty()) summary = "Launch log";
            const MeasuredText sum_mt =
                measure_text(sternbild::fonts().ui, sternbild::font_size::ui_small, summary);
            const float sum_x = panel_bb.Min.x + pad_x + diamond_half * 2.0f + std::round(8.0f * scale);
            const float sum_max_x = std::max(sum_x, close_bb.Min.x - std::round(10.0f * scale));
            const float sum_y = std::floor(top_bb.Min.y + (top_hdr_h - 1.0f - sum_mt.size.y) * 0.5f);
            dl->PushClipRect(ImVec2(sum_x, top_bb.Min.y), ImVec2(sum_max_x, top_bb.Max.y - 1.0f), true);
            draw_text_sv(dl, sum_mt.font, sum_mt.font_size, ImVec2(sum_x, sum_y),
                         vis.any_failed ? sternbild::col::error_text : sternbild::col::parchment, summary);
            dl->PopClipRect();
        } else {
            ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
            ImFont* ui_font = ImGui::GetFont();
            const float ui_sz = ImGui::GetFontSize();
            const float tracking = sternbild::metric::tracking * ui_sz;
            const float title_y = std::floor(top_bb.Min.y + (top_hdr_h - 1.0f - ui_sz) * 0.5f);
            sternbild::text_tracked(dl, ui_font, ui_sz,
                                    ImVec2(std::floor(panel_bb.Min.x + pad_x), title_y),
                                    styled_col(sternbild::col::secondary), "LAUNCH DETAILS", tracking);
            ImGui::PopFont();
        }

        const ImU32 close_bg = (close_held && close_hovered)
                                   ? sternbild::col::parchment
                                   : (close_hovered ? sternbild::col::plate_hover : sternbild::col::ground);
        const ImU32 close_ink = (close_held && close_hovered) ? sternbild::col::deep : sternbild::col::parchment;
        dl->AddRectFilled(close_bb.Min, close_bb.Max, styled_col(close_bg));
        draw_box_1px(dl, close_bb, styled_col(sternbild::col::rule));
        draw_text_sv(dl,
                     close_mt.font,
                     close_mt.font_size,
                     ImVec2(close_bb.Min.x + std::floor((close_w - close_mt.size.x) * 0.5f),
                            close_bb.Min.y + std::floor((close_h - close_mt.size.y) * 0.5f)),
                     close_ink,
                     close_label);

        const float elapsed_col_w = std::round(76.0f * scale);
        const float elapsed_right = panel_bb.Max.x - pad_x;
        const float elapsed_left = std::max(panel_bb.Min.x + pad_x, elapsed_right - elapsed_col_w);
        const float stage_x = panel_bb.Min.x + pad_x + diamond_half * 2.0f + std::round(8.0f * scale);
        const float detail_min_x = std::floor(panel_bb.Min.x + size.x * 0.50f);

        // Booktabs column header strip.
        const float hdr_y0 = top_bb.Max.y;
        const float hdr_y1 = hdr_y0 + col_hdr_h;
        ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
        ImFont* ui_font = ImGui::GetFont();
        const float ui_sz = ImGui::GetFontSize();
        const float tracking = sternbild::metric::tracking * ui_sz;
        const float hdr_text_y = std::floor(hdr_y0 + (col_hdr_h - ui_sz) * 0.5f);
        sternbild::text_tracked(dl, ui_font, ui_sz, ImVec2(stage_x, hdr_text_y),
                                styled_col(sternbild::col::secondary), "STAGE", tracking);
        if (detail_min_x + std::round(40.0f * scale) < elapsed_left) {
            sternbild::text_tracked(dl, ui_font, ui_sz, ImVec2(detail_min_x, hdr_text_y),
                                    styled_col(sternbild::col::secondary), "DETAIL", tracking);
        }
        const float el_hdr_w = sternbild::text_tracked_width(ui_font, ui_sz, "ELAPSED", tracking);
        sternbild::text_tracked(dl, ui_font, ui_sz,
                                ImVec2(std::floor(elapsed_right - el_hdr_w), hdr_text_y),
                                styled_col(sternbild::col::secondary), "ELAPSED", tracking);
        ImGui::PopFont();
        sternbild::rule_h(dl, panel_bb.Min.x + 1.0f, panel_bb.Max.x - 1.0f, hdr_y1 - 1.0f,
                          styled_col(sternbild::col::rule));

        // 5 ordered launch stages.
        const auto& stages = log.stages();
        for (std::size_t i = 0; i < stages.size(); ++i) {
            const LaunchStageEntry& entry = stages[i];
            const float y0 = hdr_y1 + static_cast<float>(i) * row_h;
            const float y1 = y0 + row_h;

            if (entry.state == LaunchStageState::active) {
                dl->AddRectFilled(ImVec2(panel_bb.Min.x + 1.0f, y0),
                                  ImVec2(panel_bb.Max.x - 1.0f, y1),
                                  styled_col(sternbild::col::plate));
            }
            if (i + 1 < stages.size()) {
                sternbild::rule_h(dl, panel_bb.Min.x + 1.0f, panel_bb.Max.x - 1.0f, y1 - 1.0f,
                                  styled_col(sternbild::col::rule_faint));
            }

            ImU32 row_mark_col = sternbild::col::faint;
            bool row_mark_filled = false;
            ImU32 label_col = sternbild::col::faint;
            ImU32 time_col = sternbild::col::faint;
            switch (entry.state) {
                case LaunchStageState::done:
                    row_mark_col = sternbild::col::live_mark;
                    row_mark_filled = true;
                    label_col = sternbild::col::parchment;
                    time_col = sternbild::col::parchment;
                    break;
                case LaunchStageState::active:
                    row_mark_col = (entry.key == LaunchStageKey::pytorch_import && log.first_launch_scan_active())
                                       ? sternbild::col::warning
                                       : sternbild::col::primary_action;
                    row_mark_filled = true;
                    label_col = sternbild::col::parchment;
                    time_col = sternbild::col::parchment;
                    break;
                case LaunchStageState::failed:
                    row_mark_col = sternbild::col::status_error;
                    row_mark_filled = true;
                    label_col = sternbild::col::error_text;
                    time_col = sternbild::col::error_text;
                    break;
                case LaunchStageState::pending:
                default:
                    row_mark_col = sternbild::col::faint;
                    row_mark_filled = false;
                    label_col = sternbild::col::faint;
                    time_col = sternbild::col::faint;
                    break;
            }

            const ImVec2 row_centre(std::floor(panel_bb.Min.x + pad_x + diamond_half) + 0.5f,
                                    std::floor((y0 + y1) * 0.5f) + 0.5f);
            sternbild::diamond(dl, row_centre, std::max(2.5f, std::round(3.0f * scale)),
                               styled_col(row_mark_col), row_mark_filled);

            const MeasuredText lbl_mt =
                measure_text(sternbild::fonts().ui, sternbild::font_size::ui_small, entry.label);
            const float lbl_y = std::floor(y0 + (row_h - lbl_mt.size.y) * 0.5f);
            const float det_x = std::max(detail_min_x, stage_x + lbl_mt.size.x + std::round(12.0f * scale));
            const float label_clip_right =
                entry.detail.empty()
                    ? (elapsed_left - std::round(8.0f * scale))
                    : std::min(elapsed_left - std::round(8.0f * scale), det_x - std::round(8.0f * scale));
            dl->PushClipRect(ImVec2(stage_x, y0), ImVec2(std::max(stage_x, label_clip_right), y1), true);
            draw_text_sv(dl, lbl_mt.font, lbl_mt.font_size, ImVec2(stage_x, lbl_y), label_col, entry.label);
            dl->PopClipRect();

            if (!entry.detail.empty() && det_x < elapsed_left - std::round(8.0f * scale)) {
                const MeasuredText det_mt =
                    measure_text(sternbild::fonts().ui, sternbild::font_size::ui_small, entry.detail);
                const float det_y = std::floor(y0 + (row_h - det_mt.size.y) * 0.5f);
                dl->PushClipRect(ImVec2(det_x, y0), ImVec2(elapsed_left - std::round(8.0f * scale), y1), true);
                draw_text_sv(dl, det_mt.font, det_mt.font_size, ImVec2(det_x, det_y),
                             sternbild::col::secondary, entry.detail);
                dl->PopClipRect();
            }

            std::string elapsed_str = entry.elapsed_text(now_ns);
            if (elapsed_str.empty()) {
                elapsed_str = kEmDash;
            }
            const MeasuredText el_mt =
                measure_text(sternbild::fonts().mono, sternbild::font_size::ui_small, elapsed_str);
            const float el_x = std::floor(elapsed_right - el_mt.size.x);
            const float el_y = std::floor(y0 + (row_h - el_mt.size.y) * 0.5f);
            draw_text_sv(dl, el_mt.font, el_mt.font_size, ImVec2(el_x, el_y), time_col, elapsed_str);
        }

        draw_box_1px(dl, panel_bb, styled_col(sternbild::col::rule));
    }
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(3);
    return panel_bb;
}

}  // namespace

float ui_scale() {
    ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui);
    const float current_size = ImGui::GetFontSize();
    ImGui::PopFont();
    const float base = sternbild::font_size::ui > 0.0f ? sternbild::font_size::ui : 15.0f;
    return std::max(0.5f, current_size / base);
}

ImRect draw_status_heartbeat(const HeartbeatSnapshot& snap,
                             bool* out_clicked,
                             bool has_launch_log) {
    if (out_clicked) *out_clicked = false;
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (!window || window->SkipItems) return ImRect();

    const float scale = ui_scale();
    const bool live_active = (snap.run_state == "running" || snap.run_state == "stepping");
    const bool starting = (snap.run_state == "starting");
    const bool disconnected = (snap.run_state == "disconnected");
    const std::string fallback = snap.run_state.empty() ? std::string("idle") : snap.run_state;
    const std::string_view text = !snap.summary_text.empty() ? std::string_view(snap.summary_text)
                                                             : std::string_view(fallback);

    const MeasuredText mt = measure_text(sternbild::fonts().mono, sternbild::font_size::ui_small, text);

    const float pad_x = std::round(4.0f * scale);
    const float half = std::max(3.0f, std::round(3.5f * scale));
    const float outer_half = half + std::max(2.0f, std::round(2.5f * scale));
    const float mark_box = std::ceil(outer_half * 2.0f + 2.0f);
    const float gap = std::round(6.0f * scale);
    const float height = std::ceil(std::max(mt.size.y + std::round(2.0f * scale), mark_box));
    const float width = std::ceil(pad_x + mark_box + gap + mt.size.x + pad_x);
    const float text_offset_y = std::floor((height - mt.size.y) * 0.5f);
    const float drop = std::max(0.0f, window->DC.CurrLineTextBaseOffset - text_offset_y);

    float y_pos = std::floor(window->DC.CursorPos.y + drop);
    const float win_bottom = window->Pos.y + window->Size.y;
    if (window->Size.y <= sternbild::metric::status_bar + 4.0f && y_pos + height > win_bottom - 1.0f) {
        y_pos = std::floor(window->Pos.y + 1.0f + std::max(0.0f, (window->Size.y - 1.0f - height) * 0.5f));
    }
    const ImVec2 pos(std::floor(window->DC.CursorPos.x), y_pos);
    const ImRect bb(pos, ImVec2(pos.x + width, pos.y + height));

    ImGui::ItemSize(ImVec2(width, height + drop), text_offset_y + drop);
    const ImGuiID id = window->GetID("##alive_heartbeat");
    if (!ImGui::ItemAdd(bb, id)) return bb;

    bool hovered = false;
    bool held = false;
    const bool pressed = ImGui::ButtonBehavior(bb, id, &hovered, &held);
    if (out_clicked) *out_clicked = pressed;

    ImDrawList* dl = window->DrawList;
    if (hovered && (has_launch_log || out_clicked != nullptr)) {
        dl->AddRectFilled(bb.Min, bb.Max, styled_col(held ? sternbild::col::plate : sternbild::col::plate_hover));
        draw_box_1px(dl, bb, styled_col(sternbild::col::rule));
    }

    const ImVec2 centre(std::floor(bb.Min.x + pad_x + mark_box * 0.5f) + 0.5f,
                        std::floor((bb.Min.y + bb.Max.y) * 0.5f) + 0.5f);

    if (live_active) {
        if (snap.pulse > 0.0f) {
            const float clamped = std::clamp(snap.pulse, 0.0f, 1.0f);
            const int alpha = std::clamp(static_cast<int>(std::lround(clamped * 215.0f)), 28, 215);
            sternbild::diamond(dl,
                               centre,
                               outer_half,
                               styled_col(sternbild::with_alpha(sternbild::col::live_mark, alpha)),
                               false);
        }
        sternbild::diamond(dl, centre, half, styled_col(sternbild::col::live_mark), true);
    } else if (starting) {
        sternbild::diamond(dl, centre, half, styled_col(sternbild::col::live_mark), false);
    } else {
        const ImU32 still_col = disconnected ? sternbild::col::warning : sternbild::col::secondary;
        sternbild::diamond(dl, centre, half, styled_col(still_col), false);
    }

    const ImU32 text_col =
        (live_active || starting) ? sternbild::col::parchment
                                  : (disconnected ? sternbild::col::warning : sternbild::col::secondary);
    draw_text_sv(dl,
                 mt.font,
                 mt.font_size,
                 ImVec2(bb.Min.x + pad_x + mark_box + gap, bb.Min.y + text_offset_y),
                 text_col,
                 text);

    if (has_launch_log) {
        draw_tooltip_text("Click to view launch log", sternbild::col::parchment, false);
    }
    return bb;
}

ImRect draw_view_freshness_in_header(ImDrawList* dl,
                                     const ImRect& header_rect,
                                     const ViewFreshness& fresh,
                                     float right_pad) {
    if (!dl || !fresh.has_data || header_rect.GetWidth() <= 0.0f || header_rect.GetHeight() <= 0.0f) {
        return ImRect();
    }
    const FreshnessSegments segs = build_freshness_segments(fresh);
    if (segs.step_part.empty() && segs.age_suffix.empty()) return ImRect();

    const float scale = ui_scale();
    const MeasuredText step_mt =
        measure_text(sternbild::fonts().mono, sternbild::font_size::ui_small, segs.step_part);
    const MeasuredText age_mt =
        measure_text(sternbild::fonts().mono, sternbild::font_size::ui_small, segs.age_suffix);
    const float total_w = (segs.step_part.empty() ? 0.0f : step_mt.size.x) +
                          (segs.age_suffix.empty() ? 0.0f : age_mt.size.x);
    const float line_h = std::max(step_mt.size.y, age_mt.size.y);

    const float pad = std::round(std::max(0.0f, right_pad) * scale);
    const float x = std::max(std::floor(header_rect.Min.x + pad),
                             std::floor(header_rect.Max.x - pad - total_w));
    const float y = std::floor(header_rect.Min.y + (header_rect.GetHeight() - 1.0f - line_h) * 0.5f);
    const ImRect text_bb(ImVec2(x, y), ImVec2(x + total_w, y + line_h));

    dl->PushClipRect(header_rect.Min, header_rect.Max, true);
    float draw_x = std::floor(x);
    if (!segs.step_part.empty()) {
        const ImU32 step_col = segs.highlight_step ? sternbild::col::primary_action : sternbild::col::secondary;
        draw_text_sv(dl, step_mt.font, step_mt.font_size, ImVec2(draw_x, y), step_col, segs.step_part);
        draw_x += step_mt.size.x;
    }
    if (!segs.age_suffix.empty()) {
        draw_text_sv(dl, age_mt.font, age_mt.font_size, ImVec2(draw_x, y), sternbild::col::secondary, segs.age_suffix);
    }
    dl->PopClipRect();
    return text_bb;
}

ImRect draw_view_freshness_inline(const ViewFreshness& fresh) {
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (!window || window->SkipItems || !fresh.has_data) return ImRect();

    const FreshnessSegments segs = build_freshness_segments(fresh);
    if (segs.step_part.empty() && segs.age_suffix.empty()) return ImRect();

    const MeasuredText step_mt =
        measure_text(sternbild::fonts().mono, sternbild::font_size::ui_small, segs.step_part);
    const MeasuredText age_mt =
        measure_text(sternbild::fonts().mono, sternbild::font_size::ui_small, segs.age_suffix);
    const float total_w = (segs.step_part.empty() ? 0.0f : step_mt.size.x) +
                          (segs.age_suffix.empty() ? 0.0f : age_mt.size.x);
    const float line_h = std::max(step_mt.size.y, age_mt.size.y);

    const ImVec2 pos(std::floor(window->DC.CursorPos.x),
                     std::floor(window->DC.CursorPos.y + window->DC.CurrLineTextBaseOffset));
    const ImRect bb(pos, ImVec2(pos.x + std::ceil(total_w), pos.y + std::ceil(line_h)));
    ImGui::ItemSize(bb.GetSize(), 0.0f);
    if (!ImGui::ItemAdd(bb, 0)) return bb;

    float draw_x = pos.x;
    if (!segs.step_part.empty()) {
        const ImU32 step_col = segs.highlight_step ? sternbild::col::primary_action : sternbild::col::secondary;
        draw_text_sv(window->DrawList, step_mt.font, step_mt.font_size, ImVec2(draw_x, pos.y),
                     step_col, segs.step_part);
        draw_x += step_mt.size.x;
    }
    if (!segs.age_suffix.empty()) {
        draw_text_sv(window->DrawList, age_mt.font, age_mt.font_size, ImVec2(draw_x, pos.y),
                     sternbild::col::secondary, segs.age_suffix);
    }
    return bb;
}

float tab_activity_marks_width(const TabMark& mark, float scale) {
    const bool show_unread = !mark.is_active && mark.has_unread_data;
    const bool show_loss = mark.has_snapshot_loss;
    if (!show_unread && !show_loss) return 0.0f;

    const float s = scale > 0.0f ? scale : ui_scale();
    const float gap = std::round(5.0f * s);
    const float dot_r = std::max(2.0f, 2.5f * s);
    const float loss_half = std::max(3.0f, std::round(3.5f * s));
    float w = 0.0f;
    if (show_unread) w += gap + std::ceil(dot_r * 2.0f);
    if (show_loss) w += gap + std::ceil(loss_half * 2.0f);
    return w;
}

void draw_tab_activity_marks_after_label(ImDrawList* dl,
                                         const ImRect& tab_rect,
                                         float label_end_x,
                                         const TabMark& mark,
                                         float scale) {
    if (!dl || tab_rect.GetWidth() <= 0.0f || tab_rect.GetHeight() <= 0.0f) return;
    const bool show_unread = !mark.is_active && mark.has_unread_data;
    const bool show_loss = mark.has_snapshot_loss;
    if (!show_unread && !show_loss) return;

    const float s = scale > 0.0f ? scale : ui_scale();
    const float gap = std::round(5.0f * s);
    const float cy = std::floor((tab_rect.Min.y + tab_rect.Max.y) * 0.5f) + 0.5f;
    float x = std::floor(label_end_x) + gap;

    dl->PushClipRect(tab_rect.Min, tab_rect.Max, true);
    if (show_unread) {
        const float dot_r = std::max(2.0f, 2.5f * s);
        const float cx = std::floor(x + dot_r) + 0.5f;
        dl->AddCircleFilled(ImVec2(cx, cy), dot_r, styled_col(sternbild::col::live_mark), 12);
        x = cx + dot_r + gap;
    }
    if (show_loss) {
        const float loss_half = std::max(3.0f, std::round(3.5f * s));
        const float cx = std::floor(x + loss_half) + 0.5f;
        sternbild::diamond(dl, ImVec2(cx, cy), loss_half, styled_col(sternbild::col::warning), true);
    }
    dl->PopClipRect();
}

void draw_tab_activity_marks_after_label(const ImRect& tab_rect,
                                         float label_end_x,
                                         const TabActivityState& state,
                                         float scale) {
    draw_tab_activity_marks_after_label(ImGui::GetWindowDrawList(), tab_rect, label_end_x, state, scale);
}

void draw_tab_activity_marks(ImDrawList* dl, const ImRect& tab_rect, const TabMark& mark) {
    if (!dl || tab_rect.GetWidth() <= 0.0f || tab_rect.GetHeight() <= 0.0f) return;
    const bool show_unread = !mark.is_active && mark.has_unread_data;
    const bool show_loss = mark.has_snapshot_loss;
    if (!show_unread && !show_loss) return;

    const float scale = ui_scale();
    const float pad_x = std::round(8.0f * scale);
    const float marks_w = tab_activity_marks_width(mark, scale);
    const float label_end_x = std::max(tab_rect.Min.x, tab_rect.Max.x - pad_x - marks_w);
    draw_tab_activity_marks_after_label(dl, tab_rect, label_end_x, mark, scale);
}

ImRect draw_instrument_tab_item(const char* id,
                                const char* label,
                                const TabMark& mark,
                                bool* clicked) {
    if (clicked) *clicked = false;
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (!window || window->SkipItems) return ImRect();

    const float scale = ui_scale();
    const std::string_view text = label ? std::string_view(label) : std::string_view();
    const MeasuredText mt = measure_text(sternbild::fonts().ui, sternbild::font_size::ui_small, text);

    const float marks_w = tab_activity_marks_width(mark, scale);
    const float pad_x = std::round(10.0f * scale);
    const float height = std::floor(std::max(mt.size.y + std::round(8.0f * scale),
                                             std::round(sternbild::metric::pane_header * scale)));
    const float width = std::ceil(pad_x + mt.size.x + marks_w + pad_x);
    const float text_y_off = std::floor((height - mt.size.y) * 0.5f);

    const ImVec2 pos(std::floor(window->DC.CursorPos.x), std::floor(window->DC.CursorPos.y));
    const ImRect bb(pos, ImVec2(pos.x + width, pos.y + height));

    ImGui::ItemSize(bb.GetSize(), text_y_off);
    const ImGuiID item_id = window->GetID(id && id[0] != '\0' ? id : (label ? label : "##alive_tab"));
    if (!ImGui::ItemAdd(bb, item_id)) return bb;

    bool hovered = false;
    bool held = false;
    const bool pressed = ImGui::ButtonBehavior(bb, item_id, &hovered, &held);
    if (clicked) *clicked = pressed;

    ImDrawList* dl = window->DrawList;
    const ImU32 bg = mark.is_active ? sternbild::col::selection_surface
                                    : (hovered ? sternbild::col::plate_hover : sternbild::col::ground);
    dl->AddRectFilled(bb.Min, bb.Max, styled_col(bg));

    if (mark.is_active) {
        sternbild::rule_h(dl, bb.Min.x, bb.Max.x, bb.Min.y, styled_col(sternbild::col::selection_mark));
        sternbild::rule_h(dl, bb.Min.x, bb.Max.x, bb.Min.y + 1.0f, styled_col(sternbild::col::selection_mark));
        sternbild::rule_v(dl, bb.Max.x - 1.0f, bb.Min.y, bb.Max.y, styled_col(sternbild::col::rule));
    } else {
        sternbild::rule_h(dl, bb.Min.x, bb.Max.x, bb.Max.y - 1.0f, styled_col(sternbild::col::rule));
        sternbild::rule_v(dl, bb.Max.x - 1.0f, bb.Min.y, bb.Max.y, styled_col(sternbild::col::rule_faint));
    }

    const ImU32 label_col = (mark.is_active || hovered) ? sternbild::col::parchment : sternbild::col::secondary;
    const float label_x = bb.Min.x + pad_x;
    draw_text_sv(dl, mt.font, mt.font_size, ImVec2(label_x, bb.Min.y + text_y_off), label_col, text);

    draw_tab_activity_marks_after_label(dl, bb, label_x + mt.size.x, mark, scale);

    if (mark.has_snapshot_loss && !mark.loss_tooltip.empty()) {
        draw_tooltip_text(mark.loss_tooltip, sternbild::col::warning, false);
    }
    return bb;
}

ImRect draw_run_sparkline(const SparklineModel& model, ImVec2 plot_size) {
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (!window || window->SkipItems) return ImRect();

    const float scale = ui_scale();
    const float plot_w = std::max(24.0f * scale, std::round(plot_size.x * scale));
    const float plot_h = std::max(12.0f * scale, std::round(plot_size.y * scale));
    const std::string fallback_readout = "Loss --";
    const std::string_view readout = !model.readout_text.empty() ? std::string_view(model.readout_text)
                                                                 : std::string_view(fallback_readout);

    const MeasuredText mt = measure_text(sternbild::fonts().mono, sternbild::font_size::ui_small, readout);
    const float gap = std::round(6.0f * scale);
    const float total_h = std::ceil(std::max(plot_h, mt.size.y));
    const float total_w = std::ceil(plot_w + gap + mt.size.x);
    const float text_offset_y = std::floor((total_h - mt.size.y) * 0.5f);
    const float drop = std::max(0.0f, window->DC.CurrLineTextBaseOffset - text_offset_y);

    const ImVec2 pos(std::floor(window->DC.CursorPos.x), std::floor(window->DC.CursorPos.y + drop));
    const ImRect total_bb(pos, ImVec2(pos.x + total_w, pos.y + total_h));
    const float plot_y = std::floor(pos.y + (total_h - plot_h) * 0.5f);
    const ImRect plot_bb(ImVec2(pos.x, plot_y), ImVec2(pos.x + plot_w, plot_y + plot_h));

    ImGui::ItemSize(ImVec2(total_w, total_h + drop), text_offset_y + drop);
    const ImGuiID id = window->GetID("##alive_sparkline");
    if (!ImGui::ItemAdd(total_bb, id)) return total_bb;

    ImDrawList* dl = window->DrawList;
    dl->AddRectFilled(plot_bb.Min, plot_bb.Max, styled_col(sternbild::col::deep));
    draw_box_1px(dl, plot_bb, styled_col(sternbild::col::rule));

    const float pad = std::max(2.0f, std::round(2.5f * scale));
    const float inner_x0 = plot_bb.Min.x + pad;
    const float inner_y0 = plot_bb.Min.y + pad;
    const float inner_w = std::max(1.0f, plot_bb.GetWidth() - 2.0f * pad);
    const float inner_h = std::max(1.0f, plot_bb.GetHeight() - 2.0f * pad);

    dl->PushClipRect(ImVec2(plot_bb.Min.x + 1.0f, plot_bb.Min.y + 1.0f),
                     ImVec2(plot_bb.Max.x - 1.0f, plot_bb.Max.y - 1.0f),
                     true);
    if (model.has_data && !model.vertices.empty()) {
        const ImU32 curve_col = styled_col(sternbild::col::plot_highlight);
        const float thickness = std::max(1.25f, 1.5f * scale);
        std::vector<ImVec2> segment;
        segment.reserve(model.vertices.size());

        auto flush_segment = [&]() {
            if (segment.size() >= 2) {
                dl->AddPolyline(segment.data(),
                                static_cast<int>(segment.size()),
                                curve_col,
                                ImDrawFlags_None,
                                thickness);
            } else if (segment.size() == 1) {
                const float r = std::max(1.25f, std::round(1.5f * scale));
                dl->AddRectFilled(ImVec2(segment[0].x - r, segment[0].y - r),
                                  ImVec2(segment[0].x + r, segment[0].y + r),
                                  curve_col);
            }
            segment.clear();
        };

        ImVec2 last_pt(inner_x0, inner_y0 + inner_h * 0.5f);
        for (const SparklineVertex& v : model.vertices) {
            if (v.segment_break) {
                flush_segment();
            }
            const float px = inner_x0 + std::clamp(v.norm_x, 0.0f, 1.0f) * inner_w;
            const float py = inner_y0 + (1.0f - std::clamp(v.norm_y, 0.0f, 1.0f)) * inner_h;
            last_pt = ImVec2(px, py);
            segment.push_back(last_pt);
        }
        flush_segment();

        const float dot_r = std::max(2.0f, std::round(2.2f * scale));
        dl->AddRectFilled(ImVec2(std::floor(last_pt.x - dot_r), std::floor(last_pt.y - dot_r)),
                          ImVec2(std::floor(last_pt.x + dot_r), std::floor(last_pt.y + dot_r)),
                          curve_col);
    } else {
        const float mid_y = std::floor((plot_bb.Min.y + plot_bb.Max.y) * 0.5f);
        sternbild::rule_h(dl, inner_x0, inner_x0 + inner_w, mid_y, styled_col(sternbild::col::rule_faint));
    }
    dl->PopClipRect();

    const ImU32 readout_col = model.has_data ? sternbild::col::parchment : sternbild::col::faint;
    draw_text_sv(dl,
                 mt.font,
                 mt.font_size,
                 ImVec2(plot_bb.Max.x + gap, pos.y + text_offset_y),
                 readout_col,
                 readout);

    if (!model.tooltip_text.empty()) {
        draw_tooltip_text(model.tooltip_text, sternbild::col::parchment, true);
    }
    return total_bb;
}

ImRect draw_agent_presence(const AgentPresenceSnapshot& presence) {
    if (presence.kind == AgentActivityKind::none || presence.text.empty()) {
        return ImRect();
    }
    std::string tooltip;
    if (!presence.agent_title.empty()) {
        tooltip = presence.agent_title + " \xC2\xB7 " + presence.text;
    }
    return draw_square_status_plate("##alive_agent_presence",
                                    presence.text,
                                    tooltip,
                                    agent_role_palette(presence.kind),
                                    false);
}

ImRect draw_connection_pill(const ConnectionPillModel& pill) {
    const std::string fallback = "Host \xC2\xB7 CPU \xC2\xB7 offline";
    const std::string_view label = !pill.text.empty() ? std::string_view(pill.text) : std::string_view(fallback);
    return draw_square_status_plate("##alive_connection_pill",
                                    label,
                                    pill.tooltip,
                                    connection_role_palette(pill.state),
                                    false);
}

ImRect draw_launch_log(LaunchLog& log,
                       std::int64_t now_ns,
                       float width,
                       ImRect* out_details_button,
                       ImRect* out_close_button) {
    if (out_details_button) *out_details_button = ImRect();
    if (out_close_button) *out_close_button = ImRect();
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (!window || window->SkipItems) return ImRect();

    const float scale = ui_scale();
    const float avail_w = ImGui::GetContentRegionAvail().x;
    const float box_w = std::floor(width > 0.0f ? width : std::max(260.0f * scale, avail_w));
    const float bar_h = std::floor(std::round(28.0f * scale));

    const ImVec2 origin(std::floor(window->DC.CursorPos.x), std::floor(window->DC.CursorPos.y));
    const ImRect bar_bb(origin, ImVec2(origin.x + box_w, origin.y + bar_h));

    // Reserve ONLY the 1-line bar height so opening Details never pushes, moves,
    // or resizes any workspace view below it.
    ImGui::ItemSize(bar_bb.GetSize(), 0.0f);
    draw_launch_bar_contents(window->DrawList, window, bar_bb, log, now_ns, scale, out_details_button);

    if (log.details_open()) {
        draw_launch_details_dropdown_window(ImVec2(bar_bb.Min.x, bar_bb.Max.y - 1.0f),
                                            box_w,
                                            log,
                                            now_ns,
                                            scale,
                                            /*include_summary_header=*/false,
                                            out_close_button);
    }

    return bar_bb;
}

ImRect draw_launch_log_overlay(const ImRect& work_area,
                               LaunchLog& log,
                               std::int64_t now_ns,
                               float scale,
                               ImRect* out_details_btn,
                               ImRect* out_close_btn) {
    if (out_details_btn) *out_details_btn = ImRect();
    if (out_close_btn) *out_close_btn = ImRect();
    if (work_area.GetWidth() <= 0.0f || work_area.GetHeight() <= 0.0f) return ImRect();

    const bool show_bar = log.should_show_content_bar();
    const bool show_dropdown = log.should_show_details_dropdown();
    if (!show_bar && !show_dropdown) return ImRect();

    const float eff_scale = scale > 0.0f ? scale : ui_scale();
    const float pad = std::round(12.0f * eff_scale);
    const float bar_h = std::floor(std::round(28.0f * eff_scale));
    const float max_w = std::max(1.0f, work_area.GetWidth() - 2.0f * pad);

    if (show_bar) {
        const ImVec2 bar_pos(std::floor(work_area.Min.x + pad), std::floor(work_area.Min.y + pad));
        const float bar_w = std::floor(max_w);
        const ImRect bar_bb(bar_pos, ImVec2(bar_pos.x + bar_w, bar_pos.y + bar_h));

        char bar_win_id[64];
        std::snprintf(bar_win_id, sizeof(bar_win_id), "##alive_launch_bar_%p", static_cast<const void*>(&log));

        ImGui::SetNextWindowPos(bar_pos, ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(bar_w, bar_h), ImGuiCond_Always);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, ImVec2(1.0f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, static_cast<ImU32>(0));

        const ImGuiWindowFlags flags =
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
            ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoFocusOnAppearing |
            ImGuiWindowFlags_NoScrollWithMouse;

        if (ImGui::Begin(bar_win_id, nullptr, flags)) {
            ImGuiWindow* bar_win = ImGui::GetCurrentWindow();
            ImGui::BringWindowToDisplayFront(bar_win);
            ImGui::SetCursorScreenPos(bar_pos);
            ImGui::ItemSize(bar_bb.GetSize(), 0.0f);
            draw_launch_bar_contents(bar_win->DrawList, bar_win, bar_bb, log, now_ns, eff_scale, out_details_btn);
        }
        ImGui::End();
        ImGui::PopStyleColor();
        ImGui::PopStyleVar(3);

        if (log.should_show_details_dropdown()) {
            draw_launch_details_dropdown_window(ImVec2(bar_bb.Min.x, bar_bb.Max.y - 1.0f),
                                                bar_w,
                                                log,
                                                now_ns,
                                                eff_scale,
                                                /*include_summary_header=*/false,
                                                out_close_btn);
        }
        return bar_bb;
    }

    // Reopened from the status bar after the launch line left the content area:
    // draw only the floating Details drop-down over work_area with a Close button.
    const float min_w = std::min(max_w, std::round(320.0f * eff_scale));
    const float dropdown_w = std::floor(std::min(max_w, std::max(min_w, std::round(640.0f * eff_scale))));
    const float dropdown_h = launch_details_dropdown_height(eff_scale, /*include_summary_header=*/true);
    const ImVec2 drop_pos(std::floor(work_area.Min.x + pad),
                          std::floor(std::max(work_area.Min.y + pad, work_area.Max.y - pad - dropdown_h)));
    return draw_launch_details_dropdown_window(drop_pos,
                                               dropdown_w,
                                               log,
                                               now_ns,
                                               eff_scale,
                                               /*include_summary_header=*/true,
                                               out_close_btn);
}

ImRect draw_view_loading_cover(const ImRect& view_rect,
                               const ViewGateStatus& gate,
                               std::string_view view_title,
                               double anim_phase_01) {
    if (!gate.covered) {
        return ImRect();
    }
    if (view_rect.GetWidth() <= 0.0f || view_rect.GetHeight() <= 0.0f) {
        return ImRect();
    }

    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (!dl) return ImRect();

    const float scale = ui_scale();
    const ImRect rect(ImVec2(std::floor(view_rect.Min.x), std::floor(view_rect.Min.y)),
                      ImVec2(std::floor(view_rect.Max.x), std::floor(view_rect.Max.y)));

    dl->PushClipRect(rect.Min, rect.Max, true);
    dl->AddRectFilled(rect.Min, rect.Max, styled_col(sternbild::col::ground));
    draw_box_1px(dl, rect, styled_col(sternbild::col::rule));

    const float margin_x = std::round(24.0f * scale);
    const float max_bar_w = std::max(40.0f * scale, rect.GetWidth() - 2.0f * margin_x);
    const float bar_w = std::floor(std::min(std::round(300.0f * scale), max_bar_w));
    const float bar_h = std::floor(std::max(6.0f, std::round(8.0f * scale)));

    const MeasuredText title_mt = measure_text(sternbild::fonts().ui, sternbild::font_size::ui, view_title);
    const MeasuredText reason_mt =
        measure_text(sternbild::fonts().ui, sternbild::font_size::ui_small, gate.reason_line);

    const float title_gap = view_title.empty() ? 0.0f : std::round(10.0f * scale);
    const float title_h = view_title.empty() ? 0.0f : title_mt.size.y;
    const float reason_gap = gate.reason_line.empty() ? 0.0f : std::round(8.0f * scale);
    const float reason_h = gate.reason_line.empty() ? 0.0f : reason_mt.size.y;
    const float block_h = title_h + title_gap + bar_h + reason_gap + reason_h;

    const float block_x = std::floor(rect.Min.x + (rect.GetWidth() - bar_w) * 0.5f);
    float cursor_y = std::floor(rect.Min.y + (rect.GetHeight() - block_h) * 0.5f);

    if (!view_title.empty()) {
        dl->PushClipRect(ImVec2(block_x, cursor_y),
                         ImVec2(block_x + bar_w, cursor_y + title_mt.size.y + 2.0f),
                         true);
        draw_text_sv(dl, title_mt.font, title_mt.font_size, ImVec2(block_x, cursor_y),
                     sternbild::col::parchment, view_title);
        dl->PopClipRect();
        cursor_y += title_h + title_gap;
    }

    // 1 px framed horizontal loading bar filled in #395 teal (col::live_mark).
    const ImRect bar_bb(ImVec2(block_x, cursor_y), ImVec2(block_x + bar_w, cursor_y + bar_h));
    dl->AddRectFilled(bar_bb.Min, bar_bb.Max, styled_col(sternbild::col::deep));
    draw_box_1px(dl, bar_bb, styled_col(sternbild::col::rule));

    const float inner_w = std::max(0.0f, bar_bb.GetWidth() - 2.0f);
    if (gate.progress_01.has_value()) {
        const float clamped_progress = std::clamp(*gate.progress_01, 0.0f, 1.0f);
        const float fill_w = std::min(inner_w, std::round(inner_w * clamped_progress));
        if (fill_w > 0.0f) {
            dl->AddRectFilled(ImVec2(bar_bb.Min.x + 1.0f, bar_bb.Min.y + 1.0f),
                              ImVec2(bar_bb.Min.x + 1.0f + fill_w, bar_bb.Max.y - 1.0f),
                              styled_col(sternbild::col::live_mark));
        }
    } else if (inner_w > 0.0f) {
        double phase = anim_phase_01;
        if (phase < 0.0 || !std::isfinite(phase)) {
            constexpr double kPeriodSec = 1.6;
            constexpr double kTwoPi = 6.28318530717958647692;
            const double t = std::fmod(std::max(0.0, ImGui::GetTime()), kPeriodSec) / kPeriodSec;
            phase = 0.5 - 0.5 * std::cos(t * kTwoPi);
        } else {
            phase = std::clamp(phase, 0.0, 1.0);
        }
        const float seg_w = std::min(inner_w, std::max(12.0f * scale, std::round(inner_w * 0.30f)));
        const float travel = std::max(0.0f, inner_w - seg_w);
        const float seg_x0 = std::floor(bar_bb.Min.x + 1.0f + travel * static_cast<float>(phase));
        const float seg_x1 = std::min(bar_bb.Max.x - 1.0f, seg_x0 + seg_w);
        if (seg_x1 > seg_x0) {
            dl->AddRectFilled(ImVec2(seg_x0, bar_bb.Min.y + 1.0f),
                              ImVec2(seg_x1, bar_bb.Max.y - 1.0f),
                              styled_col(sternbild::col::live_mark));
        }
    }
    cursor_y = bar_bb.Max.y + reason_gap;

    // One single reason line directly beneath the loading bar (zero scrolling logs).
    if (!gate.reason_line.empty()) {
        dl->PushClipRect(ImVec2(block_x, cursor_y),
                         ImVec2(block_x + bar_w, cursor_y + reason_mt.size.y + 2.0f),
                         true);
        draw_text_sv(dl, reason_mt.font, reason_mt.font_size, ImVec2(block_x, cursor_y),
                     sternbild::col::secondary, gate.reason_line);
        dl->PopClipRect();
    }

    dl->PopClipRect();
    return rect;
}

}  // namespace caliper_alive
