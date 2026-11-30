// caliper_ui_parity_app: native offscreen Metal renderer for the UI piece
// parity comparison against the browser's blueprint page (web/test/ui_parity.spec.ts).
//
//   caliper_ui_parity_app <out> [--size WxH]
//
// Renders two blueprints offscreen on Metal at 800 by 550 (default) using
// BlueprintRuntime + UiPanelHost:
//   1. healthy: exercises ui.text, ui.text_muted, ui.text_mono, ui.slider,
//      ui.row, ui.checkbox, ui.button, ui.segmented, ui.progress_bar,
//      plot.begin/plot.hline/plot.shaded/plot.line/plot.finish with PlotSpec
//      over bound series data, canvas.reserve/canvas.rect_filled/canvas.rect
//      with theme.colormap("viridis", ...), params.get, state.get, and
//      state.set. Captures healthy_before.{rgba,png}, clicks the "Boost +0.5"
//      button center via ImGuiIO, flushes UI state writes, settles, and
//      captures healthy_after.{rgba,png}.
//   2. error_card: opens plot.begin("Broken") and trips program.ui_over_steps
//      mid-plot via an infinite loop, exercising UiCheckpoint::recover() and
//      draw_ui_error_card(), capturing error_card.{rgba,png}.
//
// Writes <out>/app/report.json with the exact serialized blueprints and
// panel.data payloads (produced via panel_data_result + viewer_ui_piece),
// layout rectangles, widget bounding boxes, states before/after, and error
// metadata so web/test/ui_parity.spec.ts serves identical payloads.
//
// Exits 77 and writes <out>/skipped.txt when no Metal device is available.
#include "blueprint_runtime/blueprint_layout.h"
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "caliper_codes.gen.h"
#include "export_service.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/blueprint/state.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/panel_data.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/values.h>

#include <imgui.h>
#include <nlohmann/json.hpp>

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
        local _big = buffer.create(9 * 1024 * 1024)
    end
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
    const json report = {
        {"width", W},
        {"height", H},
        {"panels", panels_healthy},
        {"panels_error", panels_error},
        {"blueprint_healthy", blueprint_healthy_json},
        {"panel_data_healthy", panel_data_healthy_json},
        {"blueprint_error", blueprint_error_json},
        {"panel_data_error", panel_data_error_json},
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
    };
    const std::string report_text = report.dump(1);
    if (!write_file(out / "app" / "report.json", report_text.data(), report_text.size())) {
        std::fprintf(stderr, "could not write report.json\n");
        return 1;
    }
    std::printf("ui parity drawn: %dx%d, click=(%.0f,%.0f), gain %.2f->%.2f, error=%s\n",
                W, H, click_x, click_y,
                states_before.value("gain", 0.0), gain_after,
                out_error->error.code.c_str());
    return 0;
}
