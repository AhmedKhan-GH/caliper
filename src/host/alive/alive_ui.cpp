#include "alive/alive_ui.h"

#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace caliper_alive {

namespace {

constexpr const char* kEmDash = "\xE2\x80\x94";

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
    ImGui::PushID(id_salt);
    const ImGuiID item_id = window->GetID(label_text.data(), label_text.data() + label_text.size());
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

}  // namespace

float ui_scale() {
    ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui);
    const float current_size = ImGui::GetFontSize();
    ImGui::PopFont();
    const float base = sternbild::font_size::ui > 0.0f ? sternbild::font_size::ui : 15.0f;
    return std::max(0.5f, current_size / base);
}

ImRect draw_status_heartbeat(const HeartbeatSnapshot& snap) {
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (!window || window->SkipItems) return ImRect();

    const float scale = ui_scale();
    const bool live_active = (snap.run_state == "running" || snap.run_state == "stepping");
    const bool disconnected = (snap.run_state == "disconnected");
    const std::string fallback = snap.run_state.empty() ? std::string("idle") : snap.run_state;
    const std::string_view text = !snap.summary_text.empty() ? std::string_view(snap.summary_text)
                                                             : std::string_view(fallback);

    const MeasuredText mt = measure_text(sternbild::fonts().mono, sternbild::font_size::ui_small, text);

    const float half = std::max(3.0f, std::round(3.5f * scale));
    const float outer_half = half + std::max(2.0f, std::round(2.5f * scale));
    const float mark_box = std::ceil(outer_half * 2.0f + 2.0f);
    const float gap = std::round(6.0f * scale);
    const float height = std::ceil(std::max(mt.size.y, mark_box));
    const float width = std::ceil(mark_box + gap + mt.size.x);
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
    ImGui::PushID("##alive_status_heartbeat");
    const ImGuiID id = window->GetID(text.data(), text.data() + text.size());
    ImGui::PopID();
    if (!ImGui::ItemAdd(bb, id)) return bb;

    ImDrawList* dl = window->DrawList;
    const ImVec2 centre(std::floor(bb.Min.x + mark_box * 0.5f) + 0.5f,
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
    } else {
        const ImU32 still_col = disconnected ? sternbild::col::warning : sternbild::col::secondary;
        sternbild::diamond(dl, centre, half, styled_col(still_col), false);
    }

    const ImU32 text_col =
        live_active ? sternbild::col::parchment
                    : (disconnected ? sternbild::col::warning : sternbild::col::secondary);
    draw_text_sv(dl,
                 mt.font,
                 mt.font_size,
                 ImVec2(bb.Min.x + mark_box + gap, bb.Min.y + text_offset_y),
                 text_col,
                 text);
    return bb;
}

ImRect draw_view_freshness_in_header(ImDrawList* dl,
                                     const ImRect& header_rect,
                                     const ViewFreshness& fresh,
                                     float right_pad) {
    if (!dl || !fresh.has_data || header_rect.GetWidth() <= 0.0f || header_rect.GetHeight() <= 0.0f) {
        return ImRect();
    }
    const std::string_view text = !fresh.header_text.empty() ? std::string_view(fresh.header_text)
                                                             : std::string_view(fresh.age_text);
    if (text.empty()) return ImRect();

    const float scale = ui_scale();
    const MeasuredText mt = measure_text(sternbild::fonts().mono, sternbild::font_size::ui_small, text);
    const float pad = std::round(std::max(0.0f, right_pad) * scale);
    const float x = std::max(std::floor(header_rect.Min.x + pad),
                             std::floor(header_rect.Max.x - pad - mt.size.x));
    const float y = std::floor(header_rect.Min.y + (header_rect.GetHeight() - 1.0f - mt.size.y) * 0.5f);
    const ImRect text_bb(ImVec2(x, y), ImVec2(x + mt.size.x, y + mt.size.y));

    dl->PushClipRect(header_rect.Min, header_rect.Max, true);
    draw_text_sv(dl, mt.font, mt.font_size, ImVec2(x, y), sternbild::col::secondary, text);
    dl->PopClipRect();
    return text_bb;
}

ImRect draw_view_freshness_inline(const ViewFreshness& fresh) {
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (!window || window->SkipItems || !fresh.has_data) return ImRect();

    const std::string_view text = !fresh.header_text.empty() ? std::string_view(fresh.header_text)
                                                             : std::string_view(fresh.age_text);
    if (text.empty()) return ImRect();

    const MeasuredText mt = measure_text(sternbild::fonts().mono, sternbild::font_size::ui_small, text);
    const ImVec2 pos(std::floor(window->DC.CursorPos.x),
                     std::floor(window->DC.CursorPos.y + window->DC.CurrLineTextBaseOffset));
    const ImRect bb(pos, ImVec2(pos.x + std::ceil(mt.size.x), pos.y + std::ceil(mt.size.y)));
    ImGui::ItemSize(bb.GetSize(), 0.0f);
    if (!ImGui::ItemAdd(bb, 0)) return bb;

    draw_text_sv(window->DrawList, mt.font, mt.font_size, pos, sternbild::col::secondary, text);
    return bb;
}

void draw_tab_activity_marks(ImDrawList* dl, const ImRect& tab_rect, const TabMark& mark) {
    if (!dl || tab_rect.GetWidth() <= 0.0f || tab_rect.GetHeight() <= 0.0f) return;
    const bool show_unread = !mark.is_active && mark.has_unread_data;
    const bool show_loss = mark.has_snapshot_loss;
    if (!show_unread && !show_loss) return;

    const float scale = ui_scale();
    const float cy = std::floor((tab_rect.Min.y + tab_rect.Max.y) * 0.5f) + 0.5f;
    float cx = std::floor(tab_rect.Max.x - std::round(9.0f * scale)) + 0.5f;

    dl->PushClipRect(tab_rect.Min, tab_rect.Max, true);
    if (show_loss) {
        const float loss_half = std::max(3.0f, std::round(3.5f * scale));
        sternbild::diamond(dl, ImVec2(cx, cy), loss_half, styled_col(sternbild::col::warning), true);
        cx -= std::round(11.0f * scale);
    }
    if (show_unread) {
        const float dot_r = std::max(2.0f, std::round(2.8f * scale));
        dl->AddCircleFilled(ImVec2(cx, cy), dot_r, styled_col(sternbild::col::live_mark), 12);
    }
    dl->PopClipRect();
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

    const bool show_unread = !mark.is_active && mark.has_unread_data;
    const bool show_loss = mark.has_snapshot_loss;
    float marks_w = 0.0f;
    if (show_loss) marks_w += std::round(11.0f * scale);
    if (show_unread) marks_w += std::round(10.0f * scale);
    if (marks_w > 0.0f) marks_w += std::round(6.0f * scale);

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
    draw_text_sv(dl, mt.font, mt.font_size, ImVec2(bb.Min.x + pad_x, bb.Min.y + text_y_off), label_col, text);

    draw_tab_activity_marks(dl, bb, mark);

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
    ImGui::PushID("##alive_run_sparkline");
    const ImGuiID id = window->GetID(readout.data(), readout.data() + readout.size());
    ImGui::PopID();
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
                       ImRect* out_details_button) {
    if (out_details_button) *out_details_button = ImRect();
    ImGuiWindow* window = ImGui::GetCurrentWindow();
    if (!window || window->SkipItems) return ImRect();

    const float scale = ui_scale();
    const float avail_w = ImGui::GetContentRegionAvail().x;
    const float box_w = std::floor(width > 0.0f ? width : std::max(260.0f * scale, avail_w));
    const float pad_x = std::round(10.0f * scale);
    const float bar_h = std::floor(std::round(28.0f * scale));
    const float row_h = std::floor(std::round(sternbild::metric::row * scale));
    const float header_row_h = std::floor(std::round(20.0f * scale));
    const bool open = log.details_open();
    const float table_h = open ? (header_row_h + static_cast<float>(LaunchLog::kStageCount) * row_h + 2.0f) : 0.0f;
    const float total_h = bar_h + table_h;

    const ImVec2 origin(std::floor(window->DC.CursorPos.x), std::floor(window->DC.CursorPos.y));
    const ImRect bar_bb(origin, ImVec2(origin.x + box_w, origin.y + bar_h));
    const ImRect total_bb(origin, ImVec2(origin.x + box_w, origin.y + total_h));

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

    ImGui::ItemSize(total_bb.GetSize(), 0.0f);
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

    ImDrawList* dl = window->DrawList;
    dl->AddRectFilled(bar_bb.Min, bar_bb.Max, styled_col(sternbild::col::plate));
    draw_box_1px(dl, bar_bb, styled_col(sternbild::col::rule));

    // Determine bar status mark from real launch stage state.
    bool any_failed = false;
    bool any_active = false;
    for (const LaunchStageEntry& entry : log.stages()) {
        if (entry.state == LaunchStageState::failed) any_failed = true;
        if (entry.state == LaunchStageState::active) any_active = true;
    }
    ImU32 bar_mark_col = sternbild::col::secondary;
    bool bar_mark_filled = false;
    if (any_failed) {
        bar_mark_col = sternbild::col::status_error;
        bar_mark_filled = true;
    } else if (log.first_launch_scan_active()) {
        bar_mark_col = sternbild::col::warning;
        bar_mark_filled = true;
    } else if (log.complete() || any_active) {
        bar_mark_col = sternbild::col::live_mark;
        bar_mark_filled = true;
    }

    const float diamond_half = std::max(3.0f, std::round(3.5f * scale));
    const ImVec2 mark_centre(std::floor(bar_bb.Min.x + pad_x + diamond_half) + 0.5f,
                             std::floor((bar_bb.Min.y + bar_bb.Max.y) * 0.5f) + 0.5f);
    sternbild::diamond(dl, mark_centre, diamond_half, styled_col(bar_mark_col), bar_mark_filled);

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
                 any_failed ? sternbild::col::error_text : sternbild::col::parchment,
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

    // Draw the expanded 5-stage measured table below the header bar.
    if (open) {
        const ImRect table_bb(ImVec2(bar_bb.Min.x, bar_bb.Max.y - 1.0f),
                              ImVec2(bar_bb.Max.x, total_bb.Max.y));
        dl->AddRectFilled(table_bb.Min, table_bb.Max, styled_col(sternbild::col::ground));
        draw_box_1px(dl, table_bb, styled_col(sternbild::col::rule));

        const float elapsed_col_w = std::round(76.0f * scale);
        const float elapsed_right = table_bb.Max.x - pad_x;
        const float elapsed_left = std::max(table_bb.Min.x + pad_x, elapsed_right - elapsed_col_w);
        const float stage_x = table_bb.Min.x + pad_x + diamond_half * 2.0f + std::round(8.0f * scale);
        const float detail_min_x = std::floor(table_bb.Min.x + box_w * 0.50f);

        // Booktabs column header strip.
        const float hdr_y0 = table_bb.Min.y + 1.0f;
        const float hdr_y1 = hdr_y0 + header_row_h;
        ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui_small);
        ImFont* ui_font = ImGui::GetFont();
        const float ui_sz = ImGui::GetFontSize();
        const float tracking = sternbild::metric::tracking * ui_sz;
        const float hdr_text_y = std::floor(hdr_y0 + (header_row_h - ui_sz) * 0.5f);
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
        sternbild::rule_h(dl, table_bb.Min.x + 1.0f, table_bb.Max.x - 1.0f, hdr_y1 - 1.0f,
                          styled_col(sternbild::col::rule));

        // 5 ordered launch stages.
        const auto& stages = log.stages();
        for (std::size_t i = 0; i < stages.size(); ++i) {
            const LaunchStageEntry& entry = stages[i];
            const float y0 = hdr_y1 + static_cast<float>(i) * row_h;
            const float y1 = y0 + row_h;

            if (entry.state == LaunchStageState::active) {
                dl->AddRectFilled(ImVec2(table_bb.Min.x + 1.0f, y0),
                                  ImVec2(table_bb.Max.x - 1.0f, y1),
                                  styled_col(sternbild::col::plate));
            }
            if (i + 1 < stages.size()) {
                sternbild::rule_h(dl, table_bb.Min.x + 1.0f, table_bb.Max.x - 1.0f, y1 - 1.0f,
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

            const ImVec2 row_centre(std::floor(table_bb.Min.x + pad_x + diamond_half) + 0.5f,
                                    std::floor((y0 + y1) * 0.5f) + 0.5f);
            sternbild::diamond(dl, row_centre, std::max(2.5f, std::round(3.0f * scale)),
                               styled_col(row_mark_col), row_mark_filled);

            const MeasuredText lbl_mt = measure_text(sternbild::fonts().ui, sternbild::font_size::ui_small, entry.label);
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
    }

    return total_bb;
}

ImRect draw_view_loading_cover(const ImRect& view_rect,
                               float measured_progress_01,
                               const ViewGateStatus& gate,
                               std::string_view view_title) {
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

    const float clamped_progress = std::clamp(measured_progress_01, 0.0f, 1.0f);
    const float inner_w = std::max(0.0f, bar_bb.GetWidth() - 2.0f);
    const float fill_w = std::floor(inner_w * clamped_progress);
    if (fill_w > 0.0f) {
        dl->AddRectFilled(ImVec2(bar_bb.Min.x + 1.0f, bar_bb.Min.y + 1.0f),
                          ImVec2(bar_bb.Min.x + 1.0f + fill_w, bar_bb.Max.y - 1.0f),
                          styled_col(sternbild::col::live_mark));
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
