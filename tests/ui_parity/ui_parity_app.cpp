// caliper_ui_parity_app: native offscreen Metal renderer for the UI piece
// parity comparison against the browser's blueprint page (web/test/ui_parity.spec.ts).
//
//   caliper_ui_parity_app <out> [--size WxH]
//
// Renders three blueprints offscreen on Metal at 800 by 550 (default) using
// BlueprintRuntime + UiPanelHost:
//   1. healthy: exercises ui.text, ui.text_muted, ui.text_mono, ui.slider,
//      ui.row, ui.checkbox, ui.button, ui.segmented, ui.progress_bar,
//      plot.begin/plot.hline/plot.shaded/plot.line/plot.finish with PlotSpec
//      over bound series data, canvas.reserve/canvas.rect_filled/canvas.rect
//      with theme.colormap("viridis", ...), params.get, state.get, and
//      state.set. Captures healthy_before.{rgba,png}, clicks the "Boost +0.5"
//      button center via ImGuiIO, flushes UI state writes, settles, and
//      captures healthy_after.{rgba,png}.
//   2. error_card: opens plot.begin("Broken") and trips program.ui_over_memory
//      mid-plot via a 65 MiB buffer allocation, exercising UiCheckpoint::recover()
//      and draw_ui_error_card(), capturing error_card.{rgba,png}.
//   3. interaction: exercises interactive canvas.reserve("pad", 220, 96),
//      ui.image("digit_img", ...) over a 28x28 tensor, and plot.heatmap +
//      plot.drag_line_x + plot.clicked + plot.plot_to_pixels + plot.draw_rect
//      over a 4x4 matrix tensor. Captures interaction_before.{rgba,png},
//      replays Shift-click + wheel on pad, texel (14, 10) click on digit_img,
//      and cell (row=1, col=2) click on Confusion, settles, and captures
//      interaction_after.{rgba,png}.
//   4. vector: exercises canvas.begin/canvas.finish 2-D vector surface with
//      concave holed paths (evenodd), rounded rects, ellipses, polygons,
//      cubic/quadratic Bezier strokes, round/bevel/miter joins and caps,
//      nested transforms, aligned text, shape id hit-testing, and transformed
//      local_pointer drag. Captures vector_before.{rgba,png}, clicks "oval_b",
//      drags "drag_handle" (+60, +30 px = +30, +15 local units under scale 2),
//      settles, and captures vector_after.{rgba,png}.
//
// Writes <out>/app/report.json with the exact serialized blueprints and
// panel.data payloads (produced via panel_data_result + viewer_ui_piece), the page.snapshot answer of
// each blueprint for Caliper Web's copy of the runtime,
// layout rectangles, widget bounding boxes, states before/after, and error
// metadata so web/test/ui_parity.spec.ts serves identical payloads.
//
// Exits 77 and writes <out>/skipped.txt when no Metal device is available.
#include "blueprint_runtime/blueprint_layout.h"
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "caliper_codes.gen.h"
#include "export_service.h"
#include "ui_piece/ui_imgui_internal.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/blueprint/state.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/page_snapshot.h>
#include <caliper_builder/session/panel_data.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/values.h>

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>
#include <implot_internal.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace blueprint = caliper_builder::blueprint;
using caliper_builder::PanelData;
using caliper_builder::SlotData;
using caliper_builder::TensorData;
using nlohmann::json;

namespace {

bool write_file(const fs::path& p, const void* data, std::size_t n) {
    std::ofstream f(p, std::ios::binary);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    return static_cast<bool>(f);
}

int skip(const fs::path& out, const std::string& why) {
    write_file(out / "skipped.txt", why.data(), why.size());
    std::printf("skipped: %s\n", why.c_str());
    return 77;
}

TensorData f64_tensor(const std::vector<double>& v) {
    std::vector<std::uint8_t> bytes(v.size() * sizeof(double));
    if (!v.empty()) std::memcpy(bytes.data(), v.data(), bytes.size());
    caliper_builder::TensorResult r =
        TensorData::from_bytes(caliper_builder::DType::f64, {static_cast<std::int64_t>(v.size())}, std::move(bytes));
    return r.error ? TensorData() : std::move(r.tensor);
}

TensorData f64_tensor_2d(const std::vector<double>& v, std::int64_t rows, std::int64_t cols) {
    std::vector<std::uint8_t> bytes(v.size() * sizeof(double));
    if (!v.empty()) std::memcpy(bytes.data(), v.data(), bytes.size());
    caliper_builder::TensorResult r =
        TensorData::from_bytes(caliper_builder::DType::f64, {rows, cols}, std::move(bytes));
    return r.error ? TensorData() : std::move(r.tensor);
}

PanelData make_signal_panel_data(const std::string& panel_id) {
    constexpr int kCount = 64;
    std::vector<double> raw(kCount);
    std::vector<double> baseline(kCount);
    for (int i = 0; i < kCount; ++i) {
        const double t = static_cast<double>(i) * 0.25;
        raw[static_cast<std::size_t>(i)] = std::sin(t) + 0.3 * std::cos(t * 2.8);
        baseline[static_cast<std::size_t>(i)] = 0.5 * std::sin(t);
    }

    PanelData d;
    d.panel = panel_id;
    d.primitive = blueprint::Primitive::ui;

    SlotData s_raw;
    s_raw.slot = "raw";
    s_raw.binding = "signal.raw";
    s_raw.source = "signal";
    s_raw.kind = SlotData::Kind::tensor;
    s_raw.tensor = f64_tensor(raw);
    d.slots.push_back(std::move(s_raw));

    SlotData s_base;
    s_base.slot = "baseline";
    s_base.binding = "signal.baseline";
    s_base.source = "signal";
    s_base.kind = SlotData::Kind::tensor;
    s_base.tensor = f64_tensor(baseline);
    d.slots.push_back(std::move(s_base));

    return d;
}

PanelData make_interaction_panel_data(const std::string& panel_id) {
    std::vector<double> digit(28 * 28, 0.0);
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            const double dx = (static_cast<double>(x) - 13.5) / 10.0;
            const double dy = (static_cast<double>(y) - 13.5) / 10.0;
            const double r = std::sqrt(dx * dx + dy * dy);
            const double ring = std::exp(-std::pow((r - 0.72) / 0.18, 2.0));
            const double dot = std::exp(-std::pow(r / 0.22, 2.0)) * 0.65;
            digit[static_cast<std::size_t>(y * 28 + x)] = std::min(1.0, std::max(0.0, ring + dot));
        }
    }

    const std::vector<double> matrix = {
        15.0,  2.0,  1.0,  0.5,
         1.5, 13.0,  3.5,  1.0,
         0.5,  2.5, 14.0,  2.0,
         1.0,  0.5,  3.0, 12.5,
    };

    PanelData d;
    d.panel = panel_id;
    d.primitive = blueprint::Primitive::ui;

    SlotData s_digit;
    s_digit.slot = "digit";
    s_digit.binding = "interact.digit";
    s_digit.source = "interact";
    s_digit.kind = SlotData::Kind::tensor;
    s_digit.tensor = f64_tensor_2d(digit, 28, 28);
    d.slots.push_back(std::move(s_digit));

    SlotData s_matrix;
    s_matrix.slot = "matrix";
    s_matrix.binding = "interact.matrix";
    s_matrix.source = "interact";
    s_matrix.kind = SlotData::Kind::tensor;
    s_matrix.tensor = f64_tensor_2d(matrix, 4, 4);
    d.slots.push_back(std::move(s_matrix));

    return d;
}

class StaticUiPanelSource final : public caliper_host::BlueprintPanelSource {
public:
    explicit StaticUiPanelSource(std::map<std::string, PanelData> panels) : panels_(std::move(panels)) {}
    PanelData resolve(const blueprint::Blueprint& s, std::string_view panel_id) override {
        const auto it = panels_.find(std::string(panel_id));
        if (it != panels_.end()) return it->second;
        PanelData d;
        d.panel = std::string(panel_id);
        if (const blueprint::Panel* p = s.find_panel(d.panel)) d.primitive = p->primitive;
        return d;
    }

private:
    std::map<std::string, PanelData> panels_;
};

const char* const kHealthyScript = R"luau(--!strict

local overlay_mode: number = 2

local function draw(ctx: UiContext): ()
    local default_gain: number = params.get("default_gain") or 1.5
    local raw_gain: any = state.get("gain")
    local gain: number = if type(raw_gain) == "number" then raw_gain else default_gain

    local raw_show: any = state.get("show_baseline")
    local show_baseline: boolean = if type(raw_show) == "boolean" then raw_show else true

    local raw_clicks: any = state.get("boost_clicks")
    local clicks: number = if type(raw_clicks) == "number" then raw_clicks else 0

    ui.text("Signal Gain Explorer")
    ui.text_muted(string.format("%.0f x %.0f px", ctx.width, ctx.height))

    local next_gain, gain_changed = ui.slider("Gain", gain, 0.1, 4.0)
    if gain_changed then
        gain = next_gain
        state.set("gain", gain)
    end

    ui.row(function(): ()
        local next_show, show_changed = ui.checkbox("Show baseline", show_baseline)
        if show_changed then
            show_baseline = next_show
            state.set("show_baseline", show_baseline)
        end

        if ui.button("Boost +0.5") then
            gain = math.min(4.0, gain + 0.5)
            clicks = clicks + 1
            state.set("gain", gain)
            state.set("boost_clicks", clicks)
        end
    end)

    local next_mode, mode_changed = ui.segmented("Overlay", overlay_mode, { "Line", "Band" })
    if mode_changed then
        overlay_mode = next_mode
    end

    ui.progress_bar(gain / 4.0, string.format("Gain %.0f%%", (gain / 4.0) * 100.0))

    local raw_series = sources.series("raw")
    local xs: { number } = {}
    local scaled: { number } = {}
    local peak: number = 0.0
    if raw_series ~= nil then
        xs = raw_series.x
        for i = 1, #raw_series.y do
            local v = raw_series.y[i] * gain
            table.insert(scaled, v)
            local a = math.abs(v)
            if a > peak then
                peak = a
            end
        end
    end

    ui.text_mono(string.format("gain=%.2f  peak=%.3f  boosts=%d", gain, peak, clicks))

    local strip = canvas.reserve("viridis_strip", 256, 20)
    local sx0 = math.floor(strip.x)
    local sy0 = math.floor(strip.y)
    for i = 0, 15 do
        canvas.rect_filled(sx0 + i * 16, sy0, 16, 20, theme.colormap("viridis", i / 15))
    end
    canvas.rect(sx0, sy0, 256, 20, theme.rule, 1.0)

    if plot.begin("Scaled Signal", { height = 220, x_label = "step", y_label = "amplitude" }) then
        plot.hline("zero", 0.0, { color = theme.rule })
        if overlay_mode == 2 and #xs > 0 then
            plot.shaded("envelope", xs, scaled, 0.0, { fill_color = theme.accent, fill_alpha = 0.18 })
        end
        plot.line("scaled", xs, scaled, { color = theme.accent, line_weight = 2.0 })
        if show_baseline then
            local base_series = sources.series("baseline")
            if base_series ~= nil and #base_series.y > 0 then
                plot.line("baseline", base_series.x, base_series.y, { color = theme.secondary })
            end
        end
        plot.finish()
    end
end

return {
    draw = draw,
}
)luau";

const char* const kFaultScript = R"luau(--!strict

local function draw(_ctx: UiContext): ()
    if plot.begin("Broken", { height = 200 }) then
        local _big = buffer.create(65 * 1024 * 1024)
    end
end

return {
    draw = draw,
}
)luau";

const char* const kInteractionScript = R"luau(--!strict

local function draw(ctx: UiContext): ()
    local raw_pad_x: any = state.get("pad_x")
    local pad_x: number = if type(raw_pad_x) == "number" then raw_pad_x else 60
    local raw_pad_y: any = state.get("pad_y")
    local pad_y: number = if type(raw_pad_y) == "number" then raw_pad_y else 48
    local raw_pad_clicks: any = state.get("pad_clicks")
    local pad_clicks: number = if type(raw_pad_clicks) == "number" then raw_pad_clicks else 0
    local raw_pad_wheel: any = state.get("pad_wheel")
    local pad_wheel: number = if type(raw_pad_wheel) == "number" then raw_pad_wheel else 0
    local raw_pad_shift: any = state.get("pad_shift")
    local pad_shift: boolean = if type(raw_pad_shift) == "boolean" then raw_pad_shift else false
    local raw_sel_tex: any = state.get("selected_tex")
    local selected_tex: number = if type(raw_sel_tex) == "number" then raw_sel_tex else -1
    local raw_picked_cell: any = state.get("picked_cell")
    local picked_cell: number = if type(raw_picked_cell) == "number" then raw_picked_cell else 0
    local raw_thresh: any = state.get("thresh")
    local cur_thresh: number = if type(raw_thresh) == "number" then raw_thresh else 1.5

    ui.text("Interaction Surface")
    ui.text_muted(string.format("%.0f x %.0f px", ctx.width, ctx.height))

    ui.row(function(): ()
        local box, inp = canvas.reserve("pad", 220, 96)
        if not table.isfrozen(inp.buttons_clicked) or not table.isfrozen(inp.buttons_down) or
           not table.isfrozen(inp.buttons_double_clicked) or not table.isfrozen(inp.buttons_released) then
            error("CanvasInput buttons_* tables must be readonly")
        end
        if inp.buttons_clicked.left ~= inp.clicked or inp.buttons_down.left ~= inp.down or
           inp.buttons_double_clicked.left ~= inp.double_clicked or inp.buttons_released.left ~= inp.released then
            error("CanvasInput primary booleans diverged from buttons_*.left")
        end
        if inp.clicked or (inp.active and inp.down and (inp.dx ~= 0 or inp.dy ~= 0)) then
            pad_x = math.clamp(math.floor(inp.x + 0.5), 0, 220)
            pad_y = math.clamp(math.floor(inp.y + 0.5), 0, 96)
            state.set("pad_x", pad_x)
            state.set("pad_y", pad_y)
        end
        if inp.clicked then
            pad_clicks = pad_clicks + 1
            pad_shift = inp.mods.shift
            state.set("pad_clicks", pad_clicks)
            state.set("pad_shift", pad_shift)
        end
        if inp.wheel ~= 0 then
            pad_wheel = math.floor((pad_wheel + inp.wheel) * 100.0 + 0.5) / 100.0
            state.set("pad_wheel", pad_wheel)
        end

        local bx = math.floor(box.x)
        local by = math.floor(box.y)
        local bw = math.floor(box.w)
        local bh = math.floor(box.h)
        canvas.rect_filled(bx, by, bw, bh, theme.deep)
        canvas.line(bx, by + pad_y, bx + bw, by + pad_y, theme.rule, 1.0)
        canvas.line(bx + pad_x, by, bx + pad_x, by + bh, theme.rule, 1.0)
        local marker_col = if pad_shift then theme.warning else theme.accent
        canvas.circle_filled(bx + pad_x, by + pad_y, 6.0, marker_col)
        canvas.rect(bx, by, bw, bh, theme.rule, 1.0)

        local digit_tensor = sources.tensor("digit")
        if digit_tensor ~= nil then
            local img_inp = ui.image("digit_img", digit_tensor, {
                width = 84,
                height = 84,
                colormap = "viridis",
                min = 0.0,
                max = 1.0,
                border = true,
            })
            local tx = img_inp.tex_x
            local ty = img_inp.tex_y
            if not table.isfrozen(img_inp.buttons_clicked) or not table.isfrozen(img_inp.buttons_down) or
               not table.isfrozen(img_inp.buttons_double_clicked) or not table.isfrozen(img_inp.buttons_released) then
                error("ImageInput buttons_* tables must be readonly")
            end
            if img_inp.buttons_clicked.left ~= img_inp.clicked or img_inp.buttons_down.left ~= img_inp.down or
               img_inp.buttons_double_clicked.left ~= img_inp.double_clicked or img_inp.buttons_released.left ~= img_inp.released then
                error("ImageInput primary booleans diverged from buttons_*.left")
            end
            if img_inp.clicked and tx ~= nil and ty ~= nil then
                selected_tex = ty * 28 + tx
                state.set("selected_tex", selected_tex)
            end
        end
    end)

    ui.text_mono(string.format(
        "pad=(%.0f,%.0f) clicks=%d wheel=%.1f shift=%s tex=%d cell=%d thresh=%.2f",
        pad_x, pad_y, pad_clicks, pad_wheel, if pad_shift then "1" else "0",
        selected_tex, picked_cell, cur_thresh
    ))

    if plot.begin("Confusion", { height = 230, x_min = 0, x_max = 4, y_min = 0, y_max = 4, legend = false }) then
        local mat = sources.tensor("matrix")
        if mat ~= nil then
            plot.heatmap("hm", mat, {
                colormap = "plasma",
                scale_min = 0,
                scale_max = 16,
                x_min = 0,
                x_max = 4,
                y_min = 0,
                y_max = 4,
            })
        end

        local next_thresh, drag_changed = plot.drag_line_x("thresh", cur_thresh, {
            color = theme.accent,
            thickness = 2.0,
        })
        if drag_changed then
            cur_thresh = next_thresh
            state.set("thresh", cur_thresh)
        end

        local p_clicked, px, py = plot.clicked("left")
        if p_clicked then
            local col = math.clamp(math.floor(px), 0, 3)
            local row = math.clamp(3 - math.floor(py), 0, 3)
            picked_cell = row * 4 + col
            state.set("picked_cell", picked_cell)
        end

        local sel_row = math.floor(picked_cell / 4)
        local sel_col = picked_cell % 4
        local cx0, cy0 = plot.plot_to_pixels(sel_col, 4 - sel_row)
        local cx1, cy1 = plot.plot_to_pixels(sel_col + 1, 3 - sel_row)
        plot.draw_rect(cx0, cy0, cx1 - cx0, cy1 - cy0, theme.line, 2.0)
        plot.finish()
    end
end

return {
    draw = draw,
}
)luau";

const char* const kVectorScript = R"luau(--!strict

local dragging_handle: boolean = false

local function draw(ctx: UiContext): ()
    local raw_hx: any = state.get("handle_x")
    local handle_x: number = if type(raw_hx) == "number" then raw_hx else 120
    local raw_hy: any = state.get("handle_y")
    local handle_y: number = if type(raw_hy) == "number" then raw_hy else 60
    local raw_sel: any = state.get("selected_id")
    local selected_id: string = if type(raw_sel) == "string" then raw_sel else "none"
    local raw_drags: any = state.get("drag_count")
    local drag_count: number = if type(raw_drags) == "number" then raw_drags else 0
    local raw_ddx: any = state.get("last_drag_dx")
    local last_drag_dx: number = if type(raw_ddx) == "number" then raw_ddx else 0
    local raw_ddy: any = state.get("last_drag_dy")
    local last_drag_dy: number = if type(raw_ddy) == "number" then raw_ddy else 0

    ui.text("Vector Surface")
    ui.text_muted(string.format("%.0f x %.0f px", ctx.width, ctx.height))

    local inp = canvas.begin("vec_stage", 560, 320)
    canvas.rect_filled(0, 0, 560, 320, theme.deep)

    -- 1. Concave star with evenodd inner diamond hole + mitered stroke
    canvas.begin_path()
    for i = 0, 9 do
        local angle = -math.pi * 0.5 + i * (math.pi / 5.0)
        local rad = if (i % 2) == 0 then 58.0 else 28.0
        local px = 92.0 + math.cos(angle) * rad
        local py = 96.0 + math.sin(angle) * rad
        if i == 0 then
            canvas.move_to(px, py)
        else
            canvas.line_to(px, py)
        end
    end
    canvas.close_path()
    canvas.move_to(92.0, 74.0)
    canvas.line_to(114.0, 96.0)
    canvas.line_to(92.0, 118.0)
    canvas.line_to(70.0, 96.0)
    canvas.close_path()
    local star_col = if selected_id == "star_hole" then theme.warning else theme.accent
    canvas.fill(star_col, { rule = "evenodd", id = "star_hole" })
    canvas.stroke(theme.line, 2.0, { join = "miter", miter_limit = 4.0 })

    -- 2. Rounded rect + ellipse + concave polygon
    local card_col = if selected_id == "card_a" then theme.plate_hover else theme.plate
    canvas.rounded_rect_filled(180, 22, 140, 74, 14, card_col, { id = "card_a" })
    canvas.rounded_rect(180, 22, 140, 74, 14, theme.rule, 2.0, { join = "round" })
    local tw, th = canvas.text_size("Vector 2-D", { mono = false, size = 15 })
    if tw > 0 and th > 0 then
        canvas.text(250, 59, "Vector 2-D", theme.text, { mono = false, size = 15, align_x = 0.5, align_y = 0.5 })
    end

    local oval_col = if selected_id == "oval_b" then theme.warning else theme.with_alpha(theme.status_run, 220)
    canvas.ellipse_filled(430, 62, 64, 34, oval_col, { id = "oval_b" })
    canvas.ellipse(430, 62, 64, 34, theme.line, 2.0)
    canvas.text(430, 62, "OVAL", theme.deep, { mono = true, size = 13, align_x = 0.5, align_y = 0.5 })

    canvas.polygon(
        { { 355, 132 }, { 408, 116 }, { 452, 160 }, { 404, 192 }, { 386, 158 } },
        theme.with_alpha(theme.accent, 190),
        { rule = "nonzero", id = "poly_c" }
    )

    -- 3. Cubic and quadratic Bezier strokes + polylines with round/bevel/miter joins and round/square/butt caps
    canvas.bezier_cubic(26, 224, 96, 152, 168, 294, 244, 224, theme.accent, 6.0, { cap = "round", id = "curve_cubic" })
    canvas.bezier_quad(274, 232, 346, 166, 424, 240, theme.warning, 5.0, { cap = "square", id = "curve_quad" })
    canvas.polyline(
        { { 30, 286 }, { 74, 256 }, { 118, 286 }, { 162, 256 }, { 206, 286 } },
        theme.line,
        false,
        5.0,
        { join = "bevel", cap = "butt", id = "zig_bevel" }
    )
    canvas.polyline(
        { { 240, 286 }, { 284, 256 }, { 328, 286 }, { 372, 256 } },
        theme.status_run,
        false,
        5.0,
        { join = "round", cap = "round", id = "zig_round" }
    )

    -- 4. Nested rotated transform badge
    canvas.push_transform()
    canvas.translate(496, 228)
    canvas.rotate(0.35)
    canvas.scale(1.1, 0.9)
    canvas.rounded_rect_filled(-34, -20, 68, 40, 6, theme.plate_hover, { id = "rot_badge" })
    canvas.rounded_rect(-34, -20, 68, 40, 6, theme.rule, 1.5, { join = "miter" })
    canvas.text(0, 0, "ROT", theme.text, { mono = true, size = 13, align_x = 0.5, align_y = 0.5 })
    canvas.pop_transform()

    -- 5. Translated + scaled local-pointer draggable handle
    canvas.push_transform()
    canvas.translate(40, 40)
    canvas.scale(2.0, 2.0)
    local lp = canvas.local_pointer()
    if lp.pressed and inp.hit == "drag_handle" then
        dragging_handle = true
    end
    if dragging_handle and lp.dragging then
        local nx = math.clamp(math.floor(lp.x + 0.5), 10, 240)
        local ny = math.clamp(math.floor(lp.y + 0.5), 10, 130)
        if nx ~= handle_x or ny ~= handle_y then
            handle_x = nx
            handle_y = ny
            state.set("handle_x", handle_x)
            state.set("handle_y", handle_y)
        end
    elseif dragging_handle and lp.released then
        dragging_handle = false
        handle_x = math.clamp(math.floor(lp.x + 0.5), 10, 240)
        handle_y = math.clamp(math.floor(lp.y + 0.5), 10, 130)
        drag_count = drag_count + 1
        last_drag_dx = math.floor(lp.drag_x + 0.5)
        last_drag_dy = math.floor(lp.drag_y + 0.5)
        state.set("handle_x", handle_x)
        state.set("handle_y", handle_y)
        state.set("drag_count", drag_count)
        state.set("last_drag_dx", last_drag_dx)
        state.set("last_drag_dy", last_drag_dy)
    end
    canvas.line(120, 60, handle_x, handle_y, theme.secondary, 1.5, { screen_space = true })
    local handle_col = if dragging_handle then theme.warning else theme.accent
    canvas.circle_filled(handle_x, handle_y, 10, handle_col, { id = "drag_handle", hit_padding = 4 })
    canvas.circle(handle_x, handle_y, 10, theme.line, 1.5, { screen_space = true })
    canvas.pop_transform()

    canvas.rect(0, 0, 560, 320, theme.rule, 1.0)
    local frame_hit = canvas.finish()

    if inp.clicked and frame_hit ~= nil then
        selected_id = frame_hit
        state.set("selected_id", selected_id)
    end

    ui.text_mono(string.format(
        "sel=%s handle=(%.0f,%.0f) drags=%d delta=(%.0f,%.0f)",
        selected_id, handle_x, handle_y, drag_count, last_drag_dx, last_drag_dy
    ))
end

return {
    draw = draw,
}
)luau";

blueprint::Blueprint make_healthy_blueprint() {
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = "UI Parity Healthy";
    bp.instrument.description = "Healthy Luau UI piece fixture for native versus browser pixel parity.";

    blueprint::Source src;
    src.id = "signal";
    src.catalog = "table:signal";
    bp.sources.push_back(std::move(src));

    blueprint::StateVar s_gain;
    s_gain.id = "gain";
    s_gain.title = "Gain";
    s_gain.type = blueprint::StateType::number;
    s_gain.default_value = 1.5;
    s_gain.min = 0.1;
    s_gain.max = 4.0;
    bp.states.push_back(std::move(s_gain));

    blueprint::StateVar s_show;
    s_show.id = "show_baseline";
    s_show.title = "Show Baseline";
    s_show.type = blueprint::StateType::boolean;
    s_show.default_value = true;
    bp.states.push_back(std::move(s_show));

    blueprint::StateVar s_clicks;
    s_clicks.id = "boost_clicks";
    s_clicks.title = "Boost Clicks";
    s_clicks.type = blueprint::StateType::integer;
    s_clicks.default_value = 0;
    s_clicks.min = 0.0;
    s_clicks.max = 10000.0;
    bp.states.push_back(std::move(s_clicks));

    blueprint::Panel panel;
    panel.id = "explorer";
    panel.primitive = blueprint::Primitive::ui;
    panel.title = "Signal Explorer";
    blueprint::SlotValue sv_raw;
    sv_raw.bindings = {"signal.raw"};
    blueprint::SlotValue sv_base;
    sv_base.bindings = {"signal.baseline"};
    panel.bind["raw"] = std::move(sv_raw);
    panel.bind["baseline"] = std::move(sv_base);
    bp.panels.push_back(std::move(panel));

    blueprint::Piece piece;
    piece.name = "parity_signal";
    piece.version = 1;
    piece.description = "Healthy UI parity piece";
    piece.ui = blueprint::Ui{4.0};
    blueprint::PieceParam pp;
    pp.name = "default_gain";
    pp.default_value = 1.5;
    pp.min = 0.1;
    pp.max = 4.0;
    piece.params.push_back(std::move(pp));
    piece.files["ui.luau"] = kHealthyScript;
    const std::string hash = caliper_builder::programs::piece_hash(piece);
    bp.pieces.push_back(std::move(piece));

    blueprint::Program prog;
    prog.id = "signal_ui";
    prog.title = "Signal Explorer";
    blueprint::PieceRef ref;
    ref.name = "parity_signal";
    ref.version = 1;
    ref.from = blueprint::PieceFrom::inline_piece;
    ref.hash = hash;
    prog.piece = std::move(ref);
    prog.panel = "explorer";
    prog.params["default_gain"] = 1.5;
    bp.programs.push_back(std::move(prog));

    bp.layout = blueprint::LayoutNode::of_panel("explorer");
    return bp;
}

blueprint::Blueprint make_error_blueprint() {
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = "UI Parity Error Card";
    bp.instrument.description = "Mid-plot step-limit fault fixture for native versus browser error card parity.";

    blueprint::Panel panel;
    panel.id = "broken";
    panel.primitive = blueprint::Primitive::ui;
    panel.title = "Faulting UI Piece";
    bp.panels.push_back(std::move(panel));

    blueprint::Piece piece;
    piece.name = "parity_fault";
    piece.version = 1;
    piece.description = "Mid-plot memory-cap fault UI piece";
    piece.ui = blueprint::Ui{16.0};
    piece.files["ui.luau"] = kFaultScript;
    const std::string hash = caliper_builder::programs::piece_hash(piece);
    bp.pieces.push_back(std::move(piece));

    blueprint::Program prog;
    prog.id = "fault_ui";
    prog.title = "Faulting UI Piece";
    blueprint::PieceRef ref;
    ref.name = "parity_fault";
    ref.version = 1;
    ref.from = blueprint::PieceFrom::inline_piece;
    ref.hash = hash;
    prog.piece = std::move(ref);
    prog.panel = "broken";
    bp.programs.push_back(std::move(prog));

    bp.layout = blueprint::LayoutNode::of_panel("broken");
    return bp;
}

blueprint::Blueprint make_interaction_blueprint() {
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = "UI Parity Interaction";
    bp.instrument.description =
        "Interactive canvas, tensor image, and heatmap UI piece fixture for native versus browser parity.";

    blueprint::Source src;
    src.id = "interact";
    src.catalog = "tensor:interact";
    bp.sources.push_back(std::move(src));

    auto add_num_state = [&](const char* id, const char* title, double def, double lo, double hi) {
        blueprint::StateVar sv;
        sv.id = id;
        sv.title = title;
        sv.type = blueprint::StateType::number;
        sv.default_value = def;
        sv.min = lo;
        sv.max = hi;
        bp.states.push_back(std::move(sv));
    };
    auto add_int_state = [&](const char* id, const char* title, int def, double lo, double hi) {
        blueprint::StateVar sv;
        sv.id = id;
        sv.title = title;
        sv.type = blueprint::StateType::integer;
        sv.default_value = def;
        sv.min = lo;
        sv.max = hi;
        bp.states.push_back(std::move(sv));
    };

    add_num_state("pad_x", "Pad X", 60.0, 0.0, 220.0);
    add_num_state("pad_y", "Pad Y", 48.0, 0.0, 96.0);
    add_int_state("pad_clicks", "Pad Clicks", 0, 0.0, 10000.0);
    add_num_state("pad_wheel", "Pad Wheel", 0.0, -1000.0, 1000.0);

    blueprint::StateVar s_shift;
    s_shift.id = "pad_shift";
    s_shift.title = "Pad Shift";
    s_shift.type = blueprint::StateType::boolean;
    s_shift.default_value = false;
    bp.states.push_back(std::move(s_shift));

    add_int_state("selected_tex", "Selected Texel", -1, -1.0, 783.0);
    add_int_state("picked_cell", "Picked Cell", 0, 0.0, 15.0);
    add_num_state("thresh", "Threshold", 1.5, 0.0, 4.0);

    blueprint::Panel panel;
    panel.id = "interact";
    panel.primitive = blueprint::Primitive::ui;
    panel.title = "Interaction Surface";
    blueprint::SlotValue sv_digit;
    sv_digit.bindings = {"interact.digit"};
    blueprint::SlotValue sv_matrix;
    sv_matrix.bindings = {"interact.matrix"};
    panel.bind["digit"] = std::move(sv_digit);
    panel.bind["matrix"] = std::move(sv_matrix);
    bp.panels.push_back(std::move(panel));

    blueprint::Piece piece;
    piece.name = "parity_interact";
    piece.version = 1;
    piece.description = "Interactive canvas, tensor image, and heatmap UI parity piece";
    piece.ui = blueprint::Ui{16.0};
    piece.files["ui.luau"] = kInteractionScript;
    const std::string hash = caliper_builder::programs::piece_hash(piece);
    bp.pieces.push_back(std::move(piece));

    blueprint::Program prog;
    prog.id = "interact_ui";
    prog.title = "Interaction Surface";
    blueprint::PieceRef ref;
    ref.name = "parity_interact";
    ref.version = 1;
    ref.from = blueprint::PieceFrom::inline_piece;
    ref.hash = hash;
    prog.piece = std::move(ref);
    prog.panel = "interact";
    bp.programs.push_back(std::move(prog));

    bp.layout = blueprint::LayoutNode::of_panel("interact");
    return bp;
}

blueprint::Blueprint make_vector_blueprint() {
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = "UI Parity Vector Surface";
    bp.instrument.description =
        "2-D vector surface UI piece fixture for native Metal versus browser WebGPU parity.";

    auto add_num_state = [&](const char* id, const char* title, double def, double lo, double hi) {
        blueprint::StateVar sv;
        sv.id = id;
        sv.title = title;
        sv.type = blueprint::StateType::number;
        sv.default_value = def;
        sv.min = lo;
        sv.max = hi;
        bp.states.push_back(std::move(sv));
    };
    auto add_int_state = [&](const char* id, const char* title, int def, double lo, double hi) {
        blueprint::StateVar sv;
        sv.id = id;
        sv.title = title;
        sv.type = blueprint::StateType::integer;
        sv.default_value = def;
        sv.min = lo;
        sv.max = hi;
        bp.states.push_back(std::move(sv));
    };

    add_num_state("handle_x", "Handle X", 120.0, 10.0, 240.0);
    add_num_state("handle_y", "Handle Y", 60.0, 10.0, 130.0);

    blueprint::StateVar s_sel;
    s_sel.id = "selected_id";
    s_sel.title = "Selected Shape";
    s_sel.type = blueprint::StateType::text;
    s_sel.default_value = "none";
    bp.states.push_back(std::move(s_sel));

    add_int_state("drag_count", "Drag Count", 0, 0.0, 10000.0);
    add_num_state("last_drag_dx", "Last Drag DX", 0.0, -500.0, 500.0);
    add_num_state("last_drag_dy", "Last Drag DY", 0.0, -500.0, 500.0);

    blueprint::Panel panel;
    panel.id = "vector";
    panel.primitive = blueprint::Primitive::ui;
    panel.title = "Vector Surface";
    bp.panels.push_back(std::move(panel));

    blueprint::Piece piece;
    piece.name = "parity_vector";
    piece.version = 1;
    piece.description = "2-D vector surface UI parity piece";
    piece.ui = blueprint::Ui{16.0};
    piece.files["ui.luau"] = kVectorScript;
    const std::string hash = caliper_builder::programs::piece_hash(piece);
    bp.pieces.push_back(std::move(piece));

    blueprint::Program prog;
    prog.id = "vector_ui";
    prog.title = "Vector Surface";
    blueprint::PieceRef ref;
    ref.name = "parity_vector";
    ref.version = 1;
    ref.from = blueprint::PieceFrom::inline_piece;
    ref.hash = hash;
    prog.piece = std::move(ref);
    prog.panel = "vector";
    bp.programs.push_back(std::move(prog));

    bp.layout = blueprint::LayoutNode::of_panel("vector");
    return bp;
}

json snapshot_states(const blueprint::Blueprint& bp, const caliper_builder::ValueStore& values) {
    json out = json::object();
    for (const blueprint::StateVar& sv : bp.states) {
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = sv.id;
        json v = values.value(ref);
        if (v.is_null()) v = blueprint::state_initial_value(sv);
        out[sv.id] = std::move(v);
    }
    return out;
}

json build_panel_data_payload(const blueprint::Blueprint& bp, const std::string& panel_id, const PanelData& resolved,
                              const caliper_builder::ValueStore& values, const caliper_builder::StepHistory& history) {
    caliper_builder::ViewerInputs vin;
    vin.library = &caliper_builder::PieceLibrary::builtin();
    vin.values = &values;
    vin.history = &history;

    std::string digest;
    json ui_piece = caliper_builder::viewer_ui_piece(bp, panel_id, vin, &digest);
    json states = snapshot_states(bp, values);
    json r = caliper_builder::panel_data_result(bp, resolved, 1);
    if (r["data"].is_object()) {
        r["data"]["ui_piece"] = std::move(ui_piece);
        r["data"]["states"] = std::move(states);
        r["data"]["step"] = nullptr;
    }
    return r;
}

// What the runtime draws the panel from, as page.snapshot answers Caliper Web's instrument page, whose
// copy of the runtime draws it: the blueprint with its inline piece, the panel's data, the states and the
// cursor (web/test/ui_parity.spec.ts).
json page_snapshot_answer(const blueprint::Blueprint& bp, const PanelData& resolved, const caliper_builder::ValueStore& values,
                          const caliper_builder::StepHistory& history) {
    caliper_builder::PageSnapshot snap;
    snap.instrument = "ui_parity";
    snap.open_in_app = true;
    snap.blueprint_version = "fixture";
    snap.frame_version = "fixture";
    snap.blueprint_text = blueprint::to_snapshot_text(bp);
    caliper_builder::PageFrame frame;
    for (const blueprint::Panel& p : bp.panels) {
        PanelData d = p.id == resolved.panel ? resolved : PanelData();
        d.panel = p.id;
        d.primitive = p.primitive;
        frame.panels.push_back(std::make_shared<const PanelData>(std::move(d)));
    }
    const json states = snapshot_states(bp, values);
    for (auto it = states.begin(); it != states.end(); ++it) frame.states[it.key()] = it.value();
    frame.run = history.run();
    frame.cursor = history.cursor();
    frame.kept_steps = history.kept_steps();
    snap.frame = std::move(frame);
    return {{"id", "fixture"}, {"ok", true}, {"result", caliper_builder::page_snapshot_json(snap)}};
}

json rect_json(const ImRect& r) {
    return {{"x", r.Min.x}, {"y", r.Min.y}, {"w", r.GetWidth()}, {"h", r.GetHeight()}};
}

json widgets_json(const std::vector<caliper_ui::UiWidgetRect>& widgets) {
    json out = json::array();
    for (const auto& w : widgets) {
        out.push_back({
            {"kind", w.kind},
            {"label", w.label},
            {"rect", {w.rect[0], w.rect[1], w.rect[2], w.rect[3]}},
        });
    }
    return out;
}

json panels_json(const caliper_host::BlueprintLayout& layout, const caliper_host::BlueprintLook& look) {
    json out = json::array();
    const float s = look.text_scale;
    const float pad = std::round(8.0f * s);
    const float py = std::round(6.0f * s);
    for (const auto& lp : layout.panels) {
        const ImRect r(ImVec2(lp.rect.x, lp.rect.y), ImVec2(lp.rect.right(), lp.rect.bottom()));
        const float hh = caliper_host::blueprint_panel_strip_height(look, !lp.tab, r.GetHeight());
        const ImRect header(r.Min, ImVec2(r.Max.x, r.Min.y + hh));
        const ImRect content(ImVec2(r.Min.x + pad, header.Max.y + py), ImVec2(r.Max.x - pad, r.Max.y - py));
        out.push_back({
            {"id", lp.id},
            {"path", lp.path},
            {"tab", lp.tab},
            {"control", lp.control},
            {"rect", rect_json(r)},
            {"header", rect_json(header)},
            {"content", rect_json(content)},
        });
    }
    return out;
}

bool save_capture(const fs::path& dir, const std::string& stem, int w, int h, const std::vector<std::uint8_t>& px) {
    std::string png;
    return write_file(dir / (stem + ".rgba"), px.data(), px.size()) &&
           caliper_host::export_encode_png(px.data(), static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h), &png) &&
           write_file(dir / (stem + ".png"), png.data(), png.size());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: caliper_ui_parity_app <out> [--size WxH]\n");
        return 2;
    }
    const fs::path out = argv[1];
    int W = 800, H = 550;
    for (int i = 2; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--size") == 0 && std::sscanf(argv[i + 1], "%dx%d", &W, &H) != 2) return 2;
    }
    std::error_code ec;
    fs::create_directories(out / "app", ec);
    fs::remove(out / "skipped.txt", ec);

    std::string why;
    std::unique_ptr<caliper_host::BlueprintOffscreen> c = caliper_host::BlueprintOffscreen::create(W, H, 1.0f, &why);
    if (!c) return skip(out, "no Metal device (" + why + ")");
    if (!c->native_device()) return skip(out, "no Metal device (the canvas has no device)");

    // ---- 1. Healthy UI piece: before click -> click "Boost +0.5" -> after click ----
    const blueprint::Blueprint bp_healthy = make_healthy_blueprint();
    const PanelData pd_healthy = make_signal_panel_data("explorer");
    caliper_builder::StepHistory history_healthy;
    history_healthy.configure(bp_healthy);
    caliper_builder::ValueStore values_healthy;
    values_healthy.reset(bp_healthy);

    const json blueprint_healthy_json = blueprint::to_json(bp_healthy);
    const json panel_data_healthy_json =
        build_panel_data_payload(bp_healthy, "explorer", pd_healthy, values_healthy, history_healthy);
    const json snapshot_healthy_json = page_snapshot_answer(bp_healthy, pd_healthy, values_healthy, history_healthy);

    StaticUiPanelSource source_healthy({{"explorer", pd_healthy}});
    caliper_host::BlueprintRuntime rt_healthy(c->textures());
    rt_healthy.set_source(&source_healthy);
    rt_healthy.set_instrument_state(&values_healthy, &history_healthy);
    rt_healthy.set_blueprint(bp_healthy);

    // Park mouse outside the canvas so no widget is hovered during warm-up.
    c->with_context([] { ImGui::GetIO().AddMousePosEvent(-FLT_MAX, -FLT_MAX); });

    std::vector<std::uint8_t> px_before;
    if (!c->render(3, [&](const ImRect& area) { rt_healthy.draw(area, c->look()); }, &px_before, &why)) {
        std::fprintf(stderr, "render healthy_before: %s\n", why.c_str());
        return 1;
    }
    rt_healthy.flush_ui_state_writes();

    const std::optional<caliper_ui::UiPanelDrawOutput> out_before = rt_healthy.ui_panel_output("explorer");
    if (!out_before || out_before->error_card || !out_before->error.ok()) {
        std::fprintf(stderr, "healthy piece failed before click: %s %s\n",
                     out_before ? out_before->error.code.c_str() : "(none)",
                     out_before ? out_before->error.message.c_str() : "");
        return 1;
    }
    if (out_before->canvas_primitives_drawn == 0) {
        std::fprintf(stderr, "healthy piece drew zero canvas primitives before click\n");
        return 1;
    }

    const json states_before = snapshot_states(bp_healthy, values_healthy);
    const json panels_healthy = panels_json(rt_healthy.layout(), c->look());
    const json widgets_before = widgets_json(out_before->widgets);

    std::optional<caliper_ui::UiWidgetRect> boost_btn;
    for (const auto& w : out_before->widgets) {
        if (w.kind == "button" && w.label == "Boost +0.5") {
            boost_btn = w;
            break;
        }
    }
    if (!boost_btn || boost_btn->rect[2] <= 0.0f || boost_btn->rect[3] <= 0.0f) {
        std::fprintf(stderr, "could not locate Boost +0.5 button widget rect\n");
        return 1;
    }
    const float click_x = std::round(boost_btn->rect[0] + boost_btn->rect[2] * 0.5f);
    const float click_y = std::round(boost_btn->rect[1] + boost_btn->rect[3] * 0.5f);

    if (!save_capture(out / "app", "healthy_before", W, H, px_before)) {
        std::fprintf(stderr, "could not write healthy_before capture\n");
        return 1;
    }

    // Simulate left click on the button center, then park mouse away and settle 2 frames.
    std::vector<std::uint8_t> px_after;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(click_x, click_y);
        io.AddMouseButtonEvent(0, true);
    });
    if (!c->render(1, [&](const ImRect& area) { rt_healthy.draw(area, c->look()); }, nullptr, &why)) {
        std::fprintf(stderr, "render click down: %s\n", why.c_str());
        return 1;
    }
    rt_healthy.flush_ui_state_writes();

    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(click_x, click_y);
        io.AddMouseButtonEvent(0, false);
    });
    if (!c->render(1, [&](const ImRect& area) { rt_healthy.draw(area, c->look()); }, nullptr, &why)) {
        std::fprintf(stderr, "render click up: %s\n", why.c_str());
        return 1;
    }
    rt_healthy.flush_ui_state_writes();

    c->with_context([] { ImGui::GetIO().AddMousePosEvent(-FLT_MAX, -FLT_MAX); });
    if (!c->render(2, [&](const ImRect& area) { rt_healthy.draw(area, c->look()); }, &px_after, &why)) {
        std::fprintf(stderr, "render healthy_after: %s\n", why.c_str());
        return 1;
    }
    rt_healthy.flush_ui_state_writes();

    const json states_after = snapshot_states(bp_healthy, values_healthy);
    const int clicks_after = states_after.value("boost_clicks", 0);
    const double gain_after = states_after.value("gain", 0.0);
    if (clicks_after != 1 || std::fabs(gain_after - 2.0) > 1e-6) {
        std::fprintf(stderr, "expected boost_clicks=1 and gain=2.0 after click, got %s\n",
                     states_after.dump().c_str());
        return 1;
    }
    const std::optional<caliper_ui::UiPanelDrawOutput> out_after = rt_healthy.ui_panel_output("explorer");
    if (!out_after || out_after->error_card || out_after->canvas_primitives_drawn == 0) {
        std::fprintf(stderr, "healthy piece faulted or drew zero canvas primitives after click\n");
        return 1;
    }
    if (!save_capture(out / "app", "healthy_after", W, H, px_after)) {
        std::fprintf(stderr, "could not write healthy_after capture\n");
        return 1;
    }

    // ---- 2. Faulting UI piece: mid-plot memory cap -> UiCheckpoint recovery + error card ----
    const blueprint::Blueprint bp_error = make_error_blueprint();
    PanelData pd_error;
    pd_error.panel = "broken";
    pd_error.primitive = blueprint::Primitive::ui;
    caliper_builder::StepHistory history_error;
    history_error.configure(bp_error);
    caliper_builder::ValueStore values_error;
    values_error.reset(bp_error);

    const json blueprint_error_json = blueprint::to_json(bp_error);
    const json panel_data_error_json =
        build_panel_data_payload(bp_error, "broken", pd_error, values_error, history_error);
    const json snapshot_error_json = page_snapshot_answer(bp_error, pd_error, values_error, history_error);

    caliper_host::BlueprintRuntime rt_error(c->textures());
    rt_error.set_instrument_state(&values_error, &history_error);
    rt_error.set_blueprint(bp_error);

    c->with_context([] { ImGui::GetIO().AddMousePosEvent(-FLT_MAX, -FLT_MAX); });
    std::vector<std::uint8_t> px_error;
    if (!c->render(2, [&](const ImRect& area) { rt_error.draw(area, c->look()); }, &px_error, &why)) {
        std::fprintf(stderr, "render error_card: %s\n", why.c_str());
        return 1;
    }

    const std::optional<caliper_ui::UiPanelDrawOutput> out_error = rt_error.ui_panel_output("broken");
    if (!out_error || !out_error->error_card || out_error->error.code != caliper_codes::kProgramUiOverMemory) {
        std::fprintf(stderr, "expected %s error card, got card=%d code=%s msg=%s\n",
                     caliper_codes::kProgramUiOverMemory,
                     out_error ? int(out_error->error_card) : -1,
                     out_error ? out_error->error.code.c_str() : "(none)",
                     out_error ? out_error->error.message.c_str() : "");
        return 1;
    }
    if (!save_capture(out / "app", "error_card", W, H, px_error)) {
        std::fprintf(stderr, "could not write error_card capture\n");
        return 1;
    }

    const json panels_error = panels_json(rt_error.layout(), c->look());

    // ---- 3. Interaction UI piece: canvas + ui.image + plot.heatmap/drag_line_x/clicked ----
    const blueprint::Blueprint bp_interact = make_interaction_blueprint();
    const PanelData pd_interact = make_interaction_panel_data("interact");
    caliper_builder::StepHistory history_interact;
    history_interact.configure(bp_interact);
    caliper_builder::ValueStore values_interact;
    values_interact.reset(bp_interact);

    const json blueprint_interact_json = blueprint::to_json(bp_interact);
    const json panel_data_interact_json =
        build_panel_data_payload(bp_interact, "interact", pd_interact, values_interact, history_interact);
    const json snapshot_interact_json = page_snapshot_answer(bp_interact, pd_interact, values_interact, history_interact);

    StaticUiPanelSource source_interact({{"interact", pd_interact}});
    caliper_host::BlueprintRuntime rt_interact(c->textures());
    rt_interact.set_source(&source_interact);
    rt_interact.set_instrument_state(&values_interact, &history_interact);
    rt_interact.set_blueprint(bp_interact);

    c->with_context([] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddKeyEvent(ImGuiMod_Shift, false);
        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
    });

    std::vector<std::uint8_t> px_interact_before;
    if (!c->render(3, [&](const ImRect& area) { rt_interact.draw(area, c->look()); }, &px_interact_before, &why)) {
        std::fprintf(stderr, "render interaction_before: %s\n", why.c_str());
        return 1;
    }
    rt_interact.flush_ui_state_writes();

    const std::optional<caliper_ui::UiPanelDrawOutput> out_interact_before = rt_interact.ui_panel_output("interact");
    if (!out_interact_before || out_interact_before->error_card || !out_interact_before->error.ok()) {
        std::fprintf(stderr, "interaction piece failed before input: %s %s\n",
                     out_interact_before ? out_interact_before->error.code.c_str() : "(none)",
                     out_interact_before ? out_interact_before->error.message.c_str() : "");
        return 1;
    }
    if (out_interact_before->canvas_primitives_drawn == 0) {
        std::fprintf(stderr, "interaction piece drew zero canvas primitives before input\n");
        return 1;
    }

    const json interact_states_before = snapshot_states(bp_interact, values_interact);
    const json panels_interact = panels_json(rt_interact.layout(), c->look());
    const json widgets_interact_before = widgets_json(out_interact_before->widgets);

    std::optional<caliper_ui::UiWidgetRect> pad_w;
    std::optional<caliper_ui::UiWidgetRect> digit_w;
    std::optional<caliper_ui::UiWidgetRect> plot_w;
    for (const auto& w : out_interact_before->widgets) {
        if (w.kind == "canvas" && w.label == "pad") pad_w = w;
        if (w.label == "digit_img") digit_w = w;
        if (w.kind == "plot" && w.label == "Confusion") plot_w = w;
    }
    if (!pad_w || pad_w->rect[2] <= 0.0f || pad_w->rect[3] <= 0.0f) {
        std::fprintf(stderr, "could not locate pad canvas widget rect\n");
        return 1;
    }
    if (!digit_w || digit_w->rect[2] <= 0.0f || digit_w->rect[3] <= 0.0f) {
        std::fprintf(stderr, "could not locate digit_img widget rect\n");
        return 1;
    }
    if (!plot_w || plot_w->rect[2] <= 0.0f || plot_w->rect[3] <= 0.0f) {
        std::fprintf(stderr, "could not locate Confusion plot widget rect\n");
        return 1;
    }

    ImRect confusion_plot_rect;
    float plot_cell_x = 0.0f;
    float plot_cell_y = 0.0f;
    float thresh_start_x = 0.0f;
    float thresh_y = 0.0f;
    bool found_confusion_plot = false;
    if (const auto* panel_host = rt_interact.ui_panel_host("interact")) {
        const caliper_ui::UiPieceContextScope piece(*panel_host);
        ImPlotContext* pctx = ImPlot::GetCurrentContext();
        for (int i = 0; pctx && i < pctx->Plots.GetMapSize(); ++i) {
            const ImPlotPlot* p = pctx->Plots.TryGetMapData(i);
            if (p && p->Initialized && p->HasTitle() && std::strcmp(p->GetTitle(), "Confusion") == 0) {
                confusion_plot_rect = p->PlotRect;
                plot_cell_x = std::round(p->XAxis(0).PlotToPixels(2.5));
                plot_cell_y = std::round(p->YAxis(0).PlotToPixels(2.5));
                thresh_start_x = std::round(p->XAxis(0).PlotToPixels(1.5));
                thresh_y = std::round(p->YAxis(0).PlotToPixels(1.5));
                found_confusion_plot =
                    confusion_plot_rect.GetWidth() > 0.0f && confusion_plot_rect.GetHeight() > 0.0f;
                break;
            }
        }
    }
    if (!found_confusion_plot) {
        std::fprintf(stderr, "could not locate Confusion ImPlot inner rect\n");
        return 1;
    }

    const float pad_click_x = std::round(pad_w->rect[0] + 150.0f);
    const float pad_click_y = std::round(pad_w->rect[1] + 60.0f);
    // digit_img is 84x84 displaying 28x28 texels (3x3 px per texel); center of texel (14, 10) is (43, 31).
    const float digit_click_x = std::round(digit_w->rect[0] + 43.0f);
    const float digit_click_y = std::round(digit_w->rect[1] + 31.0f);

    if (!save_capture(out / "app", "interaction_before", W, H, px_interact_before)) {
        std::fprintf(stderr, "could not write interaction_before capture\n");
        return 1;
    }

    auto step_interact = [&](const char* label, int frames = 1, std::vector<std::uint8_t>* px_out = nullptr) -> bool {
        if (!c->render(frames, [&](const ImRect& area) { rt_interact.draw(area, c->look()); }, px_out, &why)) {
            std::fprintf(stderr, "render %s: %s\n", label, why.c_str());
            return false;
        }
        rt_interact.flush_ui_state_writes();
        return true;
    };

    // Action 1: Shift-click inside pad canvas at (pad.x + 150, pad.y + 60) + wheel scroll (+2.0).
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddKeyEvent(ImGuiMod_Shift, true);
        io.AddMousePosEvent(pad_click_x, pad_click_y);
    });
    if (!step_interact("interact pad hover")) return 1;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddKeyEvent(ImGuiMod_Shift, true);
        io.AddMousePosEvent(pad_click_x, pad_click_y);
        io.AddMouseButtonEvent(0, true);
    });
    if (!step_interact("interact pad down")) return 1;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddKeyEvent(ImGuiMod_Shift, true);
        io.AddMousePosEvent(pad_click_x, pad_click_y);
        io.AddMouseButtonEvent(0, false);
    });
    if (!step_interact("interact pad up")) return 1;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddKeyEvent(ImGuiMod_Shift, false);
        io.AddMousePosEvent(pad_click_x, pad_click_y);
    });
    if (!step_interact("interact pad release shift")) return 1;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMouseWheelEvent(0.0f, 2.0f);
    });
    if (!step_interact("interact pad wheel")) return 1;

    // Action 2: Click inside digit_img at center of texel (14, 10).
    c->with_context([&] { ImGui::GetIO().AddMousePosEvent(digit_click_x, digit_click_y); });
    if (!step_interact("interact digit hover")) return 1;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(digit_click_x, digit_click_y);
        io.AddMouseButtonEvent(0, true);
    });
    if (!step_interact("interact digit down")) return 1;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(digit_click_x, digit_click_y);
        io.AddMouseButtonEvent(0, false);
    });
    if (!step_interact("interact digit up")) return 1;

    // Action 3: Click cell (row = 1, col = 2) in Confusion plot.
    c->with_context([&] { ImGui::GetIO().AddMousePosEvent(plot_cell_x, plot_cell_y); });
    if (!step_interact("interact plot hover")) return 1;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(plot_cell_x, plot_cell_y);
        io.AddMouseButtonEvent(0, true);
    });
    if (!step_interact("interact plot down")) return 1;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(plot_cell_x, plot_cell_y);
        io.AddMouseButtonEvent(0, false);
    });
    if (!step_interact("interact plot up")) return 1;

    // Settle with mouse parked outside canvas and capture interaction_after.
    std::vector<std::uint8_t> px_interact_after;
    c->with_context([] { ImGui::GetIO().AddMousePosEvent(-FLT_MAX, -FLT_MAX); });
    if (!step_interact("interaction_after", 2, &px_interact_after)) return 1;

    const json interact_states_after = snapshot_states(bp_interact, values_interact);
    const bool interact_ok =
        std::fabs(interact_states_after.value("pad_x", -1.0) - 150.0) <= 1e-6 &&
        std::fabs(interact_states_after.value("pad_y", -1.0) - 60.0) <= 1e-6 &&
        interact_states_after.value("pad_clicks", 0) == 1 &&
        std::fabs(interact_states_after.value("pad_wheel", 0.0) - 2.0) <= 1e-6 &&
        interact_states_after.value("pad_shift", false) == true &&
        interact_states_after.value("selected_tex", -1) == 294 &&
        interact_states_after.value("picked_cell", -1) == 6 &&
        std::fabs(interact_states_after.value("thresh", 0.0) - 1.5) <= 1e-6;
    if (!interact_ok) {
        std::fprintf(stderr, "unexpected interaction after_states: %s\n", interact_states_after.dump().c_str());
        return 1;
    }

    const std::optional<caliper_ui::UiPanelDrawOutput> out_interact_after = rt_interact.ui_panel_output("interact");
    if (!out_interact_after || out_interact_after->error_card || out_interact_after->canvas_primitives_drawn == 0) {
        std::fprintf(stderr, "interaction piece faulted or drew zero canvas primitives after input\n");
        return 1;
    }
    if (!save_capture(out / "app", "interaction_after", W, H, px_interact_after)) {
        std::fprintf(stderr, "could not write interaction_after capture\n");
        return 1;
    }

    // ---- 4. Vector surface UI piece: canvas.begin/finish, paths, Bezier curves, transforms, hit-test & local drag ----
    const blueprint::Blueprint bp_vector = make_vector_blueprint();
    PanelData pd_vector;
    pd_vector.panel = "vector";
    pd_vector.primitive = blueprint::Primitive::ui;
    caliper_builder::StepHistory history_vector;
    history_vector.configure(bp_vector);
    caliper_builder::ValueStore values_vector;
    values_vector.reset(bp_vector);

    const json blueprint_vector_json = blueprint::to_json(bp_vector);
    const json panel_data_vector_json =
        build_panel_data_payload(bp_vector, "vector", pd_vector, values_vector, history_vector);
    const json snapshot_vector_json = page_snapshot_answer(bp_vector, pd_vector, values_vector, history_vector);

    caliper_host::BlueprintRuntime rt_vector(c->textures());
    rt_vector.set_instrument_state(&values_vector, &history_vector);
    rt_vector.set_blueprint(bp_vector);

    c->with_context([] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddKeyEvent(ImGuiMod_Shift, false);
        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
    });

    std::vector<std::uint8_t> px_vector_before;
    if (!c->render(3, [&](const ImRect& area) { rt_vector.draw(area, c->look()); }, &px_vector_before, &why)) {
        std::fprintf(stderr, "render vector_before: %s\n", why.c_str());
        return 1;
    }
    rt_vector.flush_ui_state_writes();

    const std::optional<caliper_ui::UiPanelDrawOutput> out_vector_before = rt_vector.ui_panel_output("vector");
    if (!out_vector_before || out_vector_before->error_card || !out_vector_before->error.ok()) {
        std::fprintf(stderr, "vector piece failed before input: %s %s\n",
                     out_vector_before ? out_vector_before->error.code.c_str() : "(none)",
                     out_vector_before ? out_vector_before->error.message.c_str() : "");
        return 1;
    }
    if (out_vector_before->canvas_primitives_drawn == 0) {
        std::fprintf(stderr, "vector piece drew zero canvas primitives before input\n");
        return 1;
    }

    const json vector_states_before = snapshot_states(bp_vector, values_vector);
    const json panels_vector = panels_json(rt_vector.layout(), c->look());
    const json widgets_vector_before = widgets_json(out_vector_before->widgets);

    std::optional<caliper_ui::UiWidgetRect> vec_w;
    for (const auto& w : out_vector_before->widgets) {
        if (w.kind == "canvas" && w.label == "vec_stage") {
            vec_w = w;
            break;
        }
    }
    if (!vec_w || vec_w->rect[2] <= 0.0f || vec_w->rect[3] <= 0.0f) {
        std::fprintf(stderr, "could not locate vec_stage canvas widget rect\n");
        return 1;
    }

    const float oval_click_x = std::round(vec_w->rect[0] + 430.0f);
    const float oval_click_y = std::round(vec_w->rect[1] + 62.0f);
    const float handle_start_x = std::round(vec_w->rect[0] + 280.0f);
    const float handle_start_y = std::round(vec_w->rect[1] + 160.0f);
    const float handle_end_x = std::round(vec_w->rect[0] + 340.0f);
    const float handle_end_y = std::round(vec_w->rect[1] + 190.0f);

    if (!save_capture(out / "app", "vector_before", W, H, px_vector_before)) {
        std::fprintf(stderr, "could not write vector_before capture\n");
        return 1;
    }

    auto step_vector = [&](const char* label, int frames = 1, std::vector<std::uint8_t>* px_out = nullptr) -> bool {
        if (!c->render(frames, [&](const ImRect& area) { rt_vector.draw(area, c->look()); }, px_out, &why)) {
            std::fprintf(stderr, "render %s: %s\n", label, why.c_str());
            return false;
        }
        rt_vector.flush_ui_state_writes();
        return true;
    };

    // Action 1: Click oval_b at (430, 62) in vec_stage local coords.
    c->with_context([&] { ImGui::GetIO().AddMousePosEvent(oval_click_x, oval_click_y); });
    if (!step_vector("vector oval hover")) return 1;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(oval_click_x, oval_click_y);
        io.AddMouseButtonEvent(0, true);
    });
    if (!step_vector("vector oval down")) return 1;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(oval_click_x, oval_click_y);
        io.AddMouseButtonEvent(0, false);
    });
    if (!step_vector("vector oval up")) return 1;

    // Action 2: Hover drag_handle so inp.hit caches "drag_handle", press, drag (+60, +30 px = +30, +15 local), release.
    c->with_context([&] { ImGui::GetIO().AddMousePosEvent(handle_start_x, handle_start_y); });
    if (!step_vector("vector handle hover", 2)) return 1;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(handle_start_x, handle_start_y);
        io.AddMouseButtonEvent(0, true);
    });
    if (!step_vector("vector handle down")) return 1;
    c->with_context([&] { ImGui::GetIO().AddMousePosEvent(handle_end_x, handle_end_y); });
    if (!step_vector("vector handle drag")) return 1;
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(handle_end_x, handle_end_y);
        io.AddMouseButtonEvent(0, false);
    });
    if (!step_vector("vector handle up")) return 1;

    // Park mouse away and capture vector_after.
    std::vector<std::uint8_t> px_vector_after;
    c->with_context([] { ImGui::GetIO().AddMousePosEvent(-FLT_MAX, -FLT_MAX); });
    if (!step_vector("vector_after", 2, &px_vector_after)) return 1;

    const json vector_states_after = snapshot_states(bp_vector, values_vector);
    const bool vector_ok =
        vector_states_after.value("selected_id", std::string()) == "oval_b" &&
        std::fabs(vector_states_after.value("handle_x", -1.0) - 150.0) <= 1e-6 &&
        std::fabs(vector_states_after.value("handle_y", -1.0) - 75.0) <= 1e-6 &&
        vector_states_after.value("drag_count", 0) == 1 &&
        std::fabs(vector_states_after.value("last_drag_dx", -1.0) - 30.0) <= 1e-6 &&
        std::fabs(vector_states_after.value("last_drag_dy", -1.0) - 15.0) <= 1e-6;
    if (!vector_ok) {
        std::fprintf(stderr, "unexpected vector after_states: %s\n", vector_states_after.dump().c_str());
        return 1;
    }

    const std::optional<caliper_ui::UiPanelDrawOutput> out_vector_after = rt_vector.ui_panel_output("vector");
    if (!out_vector_after || out_vector_after->error_card || out_vector_after->canvas_primitives_drawn == 0) {
        std::fprintf(stderr, "vector piece faulted or drew zero canvas primitives after input\n");
        return 1;
    }
    if (!save_capture(out / "app", "vector_after", W, H, px_vector_after)) {
        std::fprintf(stderr, "could not write vector_after capture\n");
        return 1;
    }

    const json report = {
        {"width", W},
        {"height", H},
        {"panels", panels_healthy},
        {"panels_error", panels_error},
        {"blueprint_healthy", blueprint_healthy_json},
        {"panel_data_healthy", panel_data_healthy_json},
        {"snapshot_healthy", snapshot_healthy_json},
        {"blueprint_error", blueprint_error_json},
        {"panel_data_error", panel_data_error_json},
        {"snapshot_error", snapshot_error_json},
        {"widgets", widgets_before},
        {"widgets_after", widgets_json(out_after->widgets)},
        {"button_click", {{"label", "Boost +0.5"}, {"x", click_x}, {"y", click_y}}},
        {"states_before", states_before},
        {"states_after", states_after},
        {"error",
         {
             {"code", out_error->error.code},
             {"line", out_error->error.line},
             {"message", out_error->error.message},
             {"errorCard", out_error->error_card},
         }},
        {"interaction",
         {
             {"panel_id", "interact"},
             {"blueprint", blueprint_interact_json},
             {"panel_data", panel_data_interact_json},
             {"snapshot", snapshot_interact_json},
             {"layout", panels_interact},
             {"widgets_before", widgets_interact_before},
             {"widgets_after", widgets_json(out_interact_after->widgets)},
             {"before_states", interact_states_before},
             {"after_states", interact_states_after},
             {"actions",
              {
                  {"pad_rect", {pad_w->rect[0], pad_w->rect[1], pad_w->rect[2], pad_w->rect[3]}},
                  {"digit_rect", {digit_w->rect[0], digit_w->rect[1], digit_w->rect[2], digit_w->rect[3]}},
                  {"plot_widget_rect", {plot_w->rect[0], plot_w->rect[1], plot_w->rect[2], plot_w->rect[3]}},
                  {"plot_rect", rect_json(confusion_plot_rect)},
                  {"pad_click", {{"x", pad_click_x}, {"y", pad_click_y}, {"shift", true}, {"local_x", 150}, {"local_y", 60}}},
                  {"pad_wheel", {{"x", pad_click_x}, {"y", pad_click_y}, {"delta", 2.0}}},
                  {"digit_click", {{"x", digit_click_x}, {"y", digit_click_y}, {"tex_x", 14}, {"tex_y", 10}}},
                  {"plot_click", {{"x", plot_cell_x}, {"y", plot_cell_y}, {"row", 1}, {"col", 2}, {"plot_x", 2.5}, {"plot_y", 2.5}}},
                  {"thresh_line", {{"x", thresh_start_x}, {"y", thresh_y}, {"plot_x", 1.5}}},
              }},
         }},
        {"vector",
         {
             {"panel_id", "vector"},
             {"blueprint", blueprint_vector_json},
             {"panel_data", panel_data_vector_json},
             {"snapshot", snapshot_vector_json},
             {"layout", panels_vector},
             {"widgets_before", widgets_vector_before},
             {"widgets_after", widgets_json(out_vector_after->widgets)},
             {"before_states", vector_states_before},
             {"after_states", vector_states_after},
             {"actions",
              {
                  {"canvas_rect", {vec_w->rect[0], vec_w->rect[1], vec_w->rect[2], vec_w->rect[3]}},
                  {"oval_click", {{"x", oval_click_x}, {"y", oval_click_y}, {"id", "oval_b"}}},
                  {"handle_drag",
                   {
                       {"start_x", handle_start_x},
                       {"start_y", handle_start_y},
                       {"end_x", handle_end_x},
                       {"end_y", handle_end_y},
                   }},
              }},
         }},
    };
    const std::string report_text = report.dump(1);
    if (!write_file(out / "app" / "report.json", report_text.data(), report_text.size())) {
        std::fprintf(stderr, "could not write report.json\n");
        return 1;
    }
    std::printf(
        "ui parity drawn: %dx%d, click=(%.0f,%.0f), gain %.2f->%.2f, error=%s, interact tex=%d cell=%d wheel=%.1f, vector sel=%s handle=(%.0f,%.0f)\n",
        W, H, click_x, click_y,
        states_before.value("gain", 0.0), gain_after,
        out_error->error.code.c_str(),
        interact_states_after.value("selected_tex", -1),
        interact_states_after.value("picked_cell", -1),
        interact_states_after.value("pad_wheel", 0.0),
        vector_states_after.value("selected_id", std::string()).c_str(),
        vector_states_after.value("handle_x", 0.0),
        vector_states_after.value("handle_y", 0.0));
    return 0;
}
