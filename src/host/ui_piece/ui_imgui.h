#pragma once

#include "ui_piece/ui_vm.h"

#include <imgui.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_ui {

struct UiLookColors {
    ImFont* ui_font = nullptr;
    ImFont* mono_font = nullptr;
    float ui_size = 15.0f;
    float small_size = 13.0f;
    float mono_size = 13.0f;
    float text_scale = 1.0f;
    ImU32 ground = 0;
    ImU32 deep = 0;
    ImU32 plate = 0;
    ImU32 plate_hover = 0;
    ImU32 rule = 0;
    ImU32 rule_faint = 0;
    ImU32 text = 0;
    ImU32 secondary = 0;
    ImU32 faint = 0;
    ImU32 accent = 0;
    ImU32 line = 0;
    ImU32 flat_point = 0;
};

UiLookColors sternbild_ui_look();

void draw_ui_error_card(
    ImVec2 rect_min,
    ImVec2 rect_max,
    const UiDiagnostic& diag,
    const UiLookColors& look,
    std::string_view heading = "UI piece error");

struct UiWidgetRect {
    std::string kind;                  // "button", "slider", "checkbox", "toggle", "range", "combo", "segmented", "plot", "canvas", etc.
    std::string label;
    std::array<float, 4> rect = {};    // [x, y, w, h] in window coordinates
};

struct UiForeignReviewInfo {
    std::string program_id;
    std::string piece_pin;
    std::string piece_from;
    std::string piece_hash;
    std::string origin;
    double frame_ms = limits::kFrameMsDefault;
    std::string limits_summary;
    std::string source_preview;
    bool allow_approve = false;
};

bool draw_ui_foreign_review_card(
    ImVec2 rect_min,
    ImVec2 rect_max,
    const UiForeignReviewInfo& info,
    const UiLookColors& look,
    std::vector<UiWidgetRect>* widgets_out = nullptr);

struct UiPanelDrawOutput {
    UiDiagnostic error;
    bool error_card = false;
    bool foreign_approved = false;
    std::vector<UiStateWrite> state_writes;
    std::optional<UiPickWrite> pick_write;
    std::vector<UiCursorWrite> cursor_writes;
    std::vector<UiCommandCall> commands;
    std::size_t commands_queued = 0;
    std::uint64_t frames = 0;
    std::uint64_t steps_used = 0;
    std::size_t memory_bytes = 0;
    std::size_t widgets_drawn = 0;
    std::size_t plot_points_drawn = 0;
    std::size_t canvas_primitives_drawn = 0;
    std::vector<UiWidgetRect> widgets;
};

class UiPanelHost {
public:
    UiPanelHost();
    ~UiPanelHost();
    UiPanelHost(const UiPanelHost&) = delete;
    UiPanelHost& operator=(const UiPanelHost&) = delete;

    void set_piece(
        std::string program_id,
        std::string piece_hash,
        std::string source,
        const UiFrameLimits& lim = {});

    void set_refused(std::string program_id, UiDiagnostic refusal);

    void set_foreign_review(UiForeignReviewInfo info);

    UiPanelDrawOutput draw(
        ImVec2 content_min,
        ImVec2 content_max,
        const UiFrameInput& input,
        const UiLookColors& look);

    const UiDiagnostic& diagnostic() const;
    std::uint64_t frames_drawn() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_ui
