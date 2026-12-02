#include <doctest/doctest.h>

#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_vm.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>
#include <implot_internal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct HeadlessImGui {
    ImGuiContext* imgui = nullptr;
    ImPlotContext* implot = nullptr;

    HeadlessImGui() {
        imgui = ImGui::CreateContext();
        implot = ImPlot::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.DisplaySize = ImVec2(960.0f, 640.0f);
        io.DeltaTime = 1.0f / 60.0f;
        io.ConfigErrorRecoveryEnableAssert = false;
        io.ConfigErrorRecoveryEnableTooltip = false;
        io.ConfigErrorRecoveryEnableDebugLog = false;

        unsigned char* pixels = nullptr;
        int w = 0;
        int h = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
        io.Fonts->SetTexID(static_cast<ImTextureID>(1));
        io.AddFocusEvent(true);
    }

    ~HeadlessImGui() {
        if (ImGui::GetCurrentContext() && ImGui::GetCurrentContext()->WithinFrameScope)
            ImGui::EndFrame();
        ImPlot::DestroyContext(implot);
        ImGui::DestroyContext(imgui);
    }

    void new_frame() { ImGui::NewFrame(); }
    void end_frame() { ImGui::EndFrame(); }
};

class NullBackend final : public caliper_ui::UiBackend {
public:
    void text(std::string_view, bool, bool) override {}
    bool button(std::string_view, float, float) override { return false; }
    std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
    std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
    bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return true; }
    void plot_line(std::string_view, const double*, const double*, std::size_t) override {}
    void plot_finish() override {}
};

caliper_ui::UiPanelDrawOutput draw_host_frame(
    caliper_ui::UiPanelHost& host,
    const caliper_ui::UiFrameInput& input,
    ImVec2 pmin,
    ImVec2 pmax,
    int* out_vtx_count = nullptr) {
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(960.0f, 640.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::Begin(
        "##linked_picks_test",
        nullptr,
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
            ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleVar(2);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    (void)dl;
    caliper_ui::UiPanelDrawOutput out = host.draw(pmin, pmax, input, caliper_ui::sternbild_ui_look());
    ImGui::End();
    if (out_vtx_count) {
        int total_vtx = 0;
        const ImGuiContext* g = ImGui::GetCurrentContext();
        if (g) {
            for (const ImGuiWindow* w : g->Windows) {
                if (w && w->Active && w->DrawList)
                    total_vtx += w->DrawList->VtxBuffer.Size;
            }
        }
        *out_vtx_count = total_vtx;
    }
    return out;
}

}  // namespace

TEST_CASE("linked picks: strict Luau types cover key spaces, versioned picks, and mark options") {
    const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local v0: number = picks.version()
        local vp: number = picks.version("probe")
        local h: PickData? = picks.hovered("probe")
        local s: PickData? = picks.selection("probe")
        if h ~= nil then
            local _hk: (number | string)? = h.key
            local _hs: string? = h.space
            local _hp: string? = h.panel
            local _hv: number = h.version
            state.set("hv", _hv + v0 + vp)
        end
        if s ~= nil then
            local _sk: { number | string }? = s.keys
            local _sv: number = s.version
            state.set("sv", _sv + (_sk and #_sk or 0))
        end

        picks.hover(7)
        picks.hover("tile_a")
        picks.hover({ key = 7, space = "probe" })
        picks.hover({ clear = true, space = "probe" })
        picks.hover(nil)

        picks.select(3)
        picks.select("tile_b")
        picks.select({ keys = { 1, 3, 7 }, space = "probe" })
        picks.select({ clear = true, space = "probe" })
        picks.select(nil)

        canvas.begin("c", 160, 120)
        canvas.rect_filled(4, 4, 24, 24, theme.accent, { key = 0, key_space = "probe", auto_highlight = true, selectable = true })
        canvas.rect(34, 4, 24, 24, theme.text, 1.5, { key = "k1", key_space = "probe" })
        canvas.text(4, 40, "hi", theme.text, { key = 2, key_space = "probe" })
        local _hit_m: boolean = canvas.mark(4, 60, 24, 24, { key = 3, key_space = "probe", auto_highlight = true, selectable = true })
        canvas.image(64, 4, 48, 48, "probe_img", { key_space = "probe", auto_highlight = true, selectable = true })
        canvas.finish()

        ui.image("img0", "probe_img", { width = 48, height = 48, key_space = "probe", auto_highlight = true, selectable = true })

        if plot.begin("p", { width = 160, height = 100 }) then
            plot.scatter("pts", "probe", { x = 1, y = 2, marker_size = 6, auto_highlight = true, selectable = true })
            plot.scatter("pts2", { 0, 1 }, { 1, 2 }, { keys = { 10, 11 }, key_space = "probe" })
            plot.bars("bars", "probe", { x = 1, y = 2, key_space = "probe" })
            plot.heatmap("hm", "probe_img", { key_space = "probe", auto_highlight = true, selectable = true })
            plot.finish()
        end

        if scene.begin("sc", 160, 100) then
            scene.points("pts", { source = "probe", key_space = "probe", auto_highlight = true, selectable = true })
            scene.lines("lns", { source = "probe", key_space = "probe", auto_highlight = false })
            scene.finish()
        end
    end,
}
)luau";

    caliper_ui::UiVm vm;
    const bool ok = vm.load(src);
    const caliper_ui::UiDiagnostic& diag = vm.diagnostic();
    INFO("typecheck error: " << diag.code << ": " << diag.message << " line=" << diag.line);
    CHECK(ok);
    CHECK(diag.ok());
}

TEST_CASE("linked picks: version monotonicity, idempotent writes, multi-key selection, and clear bumps") {
    const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local v0 = picks.version("probe")

        picks.hover({ key = 7, space = "probe" })
        local h1 = picks.hovered("probe")
        local v1 = h1 and h1.version or -1
        local k1 = (h1 and typeof(h1.key) == "number") and h1.key or -1

        -- Re-hovering the identical key must not bump version.
        picks.hover({ key = 7, space = "probe" })
        local h2 = picks.hovered("probe")
        local v2 = h2 and h2.version or -1

        -- Changing hovered key bumps version by 1.
        picks.hover({ key = 8, space = "probe" })
        local h3 = picks.hovered("probe")
        local v3 = h3 and h3.version or -1

        -- Clearing hover clears hovered() and still bumps version.
        picks.hover({ clear = true, space = "probe" })
        local h4 = picks.hovered("probe")
        local h4_nil = h4 == nil and 1 or 0
        local v4 = picks.version("probe")

        -- Multi-key selection sets key (first) and keys (array) and bumps version.
        picks.select({ keys = { 2, 5, 9 }, space = "probe" })
        local s5 = picks.selection("probe")
        local v5 = s5 and s5.version or -1
        local s5_count = (s5 and s5.keys) and #s5.keys or -1
        local s5_first = (s5 and typeof(s5.key) == "number") and s5.key or -1

        -- Clearing selection clears selection() and bumps version again.
        picks.select({ clear = true, space = "probe" })
        local s6 = picks.selection("probe")
        local s6_nil = s6 == nil and 1 or 0
        local v6 = picks.version("probe")
        local vg = picks.version()

        state.set("summary", string.format(
            "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",
            v0, v1, k1, v2, v3, h4_nil, v4, v5, s5_count, s5_first, s6_nil, v6, vg))
    end,
}
)luau";

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);

    caliper_ui::UiFrameInput in;
    in.panel_id = "panel_a";
    in.width = 320.0f;
    in.height = 240.0f;
    in.frame = 1;

    NullBackend backend;
    const caliper_ui::UiFrameResult res = vm.frame(in, backend);
    REQUIRE_MESSAGE(res.error.ok(), res.error.code << ": " << res.error.message);

    REQUIRE(res.state_writes.size() == 1);
    CHECK(res.state_writes[0].id == "summary");
    CHECK(res.state_writes[0].value == "0,1,7,1,2,1,3,4,3,2,1,5,5");
}

TEST_CASE("linked picks: string keys, slot-to-root-source aliasing, and multi-space lookup") {
    const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        picks.hover({ key = "alpha", space = "tiles_slot" })
        local by_root = picks.hovered("probe_root")
        local by_slot = picks.hovered("tiles_slot")
        local by_panel = picks.hovered("grid_panel")
        local by_nil = picks.hovered()
        state.set("root_key", (by_root and typeof(by_root.key) == "string") and by_root.key or "")
        state.set("root_space", (by_root and by_root.space) or "")
        state.set("slot_key", (by_slot and typeof(by_slot.key) == "string") and by_slot.key or "")
        state.set("panel_key", (by_panel and typeof(by_panel.key) == "string") and by_panel.key or "")
        state.set("nil_key", (by_nil and typeof(by_nil.key) == "string") and by_nil.key or "")

        -- Writing to a separate key space does not clobber probe_root.
        picks.hover({ key = 42, space = "other_space" })
        local still_root = picks.hovered("probe_root")
        local latest = picks.hovered()
        state.set("still_root", (still_root and typeof(still_root.key) == "string") and still_root.key or "")
        state.set("latest_space", (latest and latest.space) or "")
        state.set("latest_key", (latest and typeof(latest.key) == "number") and latest.key or -1)
    end,
}
)luau";

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);

    caliper_ui::UiFrameInput in;
    in.panel_id = "grid_panel";
    in.width = 320.0f;
    in.height = 240.0f;
    in.frame = 1;
    in.slot_to_source["tiles_slot"] = "probe_root";

    NullBackend backend;
    const caliper_ui::UiFrameResult res = vm.frame(in, backend);
    REQUIRE_MESSAGE(res.error.ok(), res.error.code << ": " << res.error.message);

    std::map<std::string, nlohmann::json> vals;
    for (const auto& sw : res.state_writes)
        vals[sw.id] = sw.value;

    CHECK(vals["root_key"] == "alpha");
    CHECK(vals["root_space"] == "probe_root");
    CHECK(vals["slot_key"] == "alpha");
    CHECK(vals["panel_key"] == "alpha");
    CHECK(vals["nil_key"] == "alpha");
    CHECK(vals["still_root"] == "alpha");
    CHECK(vals["latest_space"] == "other_space");
    CHECK(vals["latest_key"] == 42.0);
}

TEST_CASE("linked picks: zero-lag same-frame canvas tile hover, click, mark, and auto_highlight suppression") {
    HeadlessImGui gui;

    const std::string src_auto = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        canvas.begin("tiles", 200, 100)
        canvas.rect_filled(10, 10, 40, 40, theme.plate, { key = 7, key_space = "probe", auto_highlight = true, selectable = true })
        canvas.mark(70, 10, 40, 40, { key = "m_hot", key_space = "marks", auto_highlight = true, selectable = true })
        canvas.finish()
        local h = picks.hovered("probe")
        state.set("hov_key", (h and typeof(h.key) == "number") and h.key or -1)
        state.set("hov_ver", h and h.version or 0)
        local s = picks.selection("probe")
        state.set("sel_key", (s and typeof(s.key) == "number") and s.key or -1)
    end,
}
)luau";

    const std::string src_no_hl = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        canvas.begin("tiles", 200, 100)
        canvas.rect_filled(10, 10, 40, 40, theme.plate, { key = 7, key_space = "probe", auto_highlight = false, selectable = true })
        canvas.mark(70, 10, 40, 40, { key = "m_hot", key_space = "marks", auto_highlight = false, selectable = true })
        canvas.finish()
    end,
}
)luau";

    caliper_ui::UiPanelHost host_auto;
    host_auto.set_piece("p_auto", "h_auto", src_auto);

    // Warmup 1 idle frame so Dear ImGui registers host_auto's child window before pointer entry.
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
    caliper_ui::UiFrameInput in0;
    in0.panel_id = "tile_grid";
    in0.width = 240.0f;
    in0.height = 160.0f;
    in0.frame = 0;
    gui.new_frame();
    draw_host_frame(host_auto, in0, ImVec2(0.0f, 0.0f), ImVec2(240.0f, 160.0f));
    gui.end_frame();

    // Frame 1: Move pointer directly onto tile 7 (screen x=30, y=30) with zero prior hover frames!
    io.AddMousePosEvent(30.0f, 30.0f);
    gui.new_frame();
    caliper_ui::UiFrameInput in1 = in0;
    in1.frame = 1;
    int vtx_auto = 0;
    const caliper_ui::UiPanelDrawOutput out1 =
        draw_host_frame(host_auto, in1, ImVec2(0.0f, 0.0f), ImVec2(240.0f, 160.0f), &vtx_auto);
    gui.end_frame();

    REQUIRE_MESSAGE(out1.error.ok(), out1.error.code << ": " << out1.error.message);
    REQUIRE(out1.hover_writes.size() == 1);
    CHECK(out1.hover_writes[0].space == "probe");
    REQUIRE(out1.hover_writes[0].pick.has_value());
    CHECK(out1.hover_writes[0].pick->key == caliper_ui::UiPickKey::from_int(7));
    CHECK(out1.hover_writes[0].explicit_write == false);

    // Same-frame picks.hovered() read AFTER canvas.finish() already sees key=7, version=1!
    std::map<std::string, double> st1;
    for (const auto& sw : out1.state_writes)
        if (sw.value.is_number()) st1[sw.id] = sw.value.get<double>();
    CHECK(st1["hov_key"] == 7.0);
    CHECK(st1["hov_ver"] == 1.0);

    // Frame 2-3: Click (press + release) on tile 7 emits pick_writes immediately on release frame.
    io.AddMouseButtonEvent(0, true);
    gui.new_frame();
    caliper_ui::UiFrameInput in2 = in1;
    in2.frame = 2;
    draw_host_frame(host_auto, in2, ImVec2(0.0f, 0.0f), ImVec2(240.0f, 160.0f));
    gui.end_frame();
    io.AddMouseButtonEvent(0, false);
    gui.new_frame();
    in2.frame = 3;
    const caliper_ui::UiPanelDrawOutput out2 =
        draw_host_frame(host_auto, in2, ImVec2(0.0f, 0.0f), ImVec2(240.0f, 160.0f));
    gui.end_frame();

    REQUIRE(out2.error.ok());
    REQUIRE(!out2.pick_writes.empty());
    CHECK(out2.pick_writes.back().space == "probe");
    CHECK(out2.pick_writes.back().clear == false);
    CHECK(out2.pick_writes.back().fields.value("key", -1) == 7);

    // Frame 4: Move onto invisible canvas.mark (x=90, y=30) -> zero-lag string key hover + highlight!
    io.AddMousePosEvent(90.0f, 30.0f);
    gui.new_frame();
    caliper_ui::UiFrameInput in3 = in1;
    in3.frame = 4;
    int mark_vtx_auto = 0;
    const caliper_ui::UiPanelDrawOutput out3 =
        draw_host_frame(host_auto, in3, ImVec2(0.0f, 0.0f), ImVec2(240.0f, 160.0f), &mark_vtx_auto);
    gui.end_frame();

    REQUIRE(out3.error.ok());
    REQUIRE(out3.hover_writes.size() == 1);
    CHECK(out3.hover_writes[0].space == "marks");
    REQUIRE(out3.hover_writes[0].pick.has_value());
    CHECK(out3.hover_writes[0].pick->key == caliper_ui::UiPickKey::from_string("m_hot"));

    // Compare vertex count with auto_highlight=false in a clean non-overlapping host.
    caliper_ui::UiPanelHost host_no_hl;
    host_no_hl.set_piece("p_no_hl", "h_no_hl", src_no_hl);
    io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
    gui.new_frame();
    draw_host_frame(host_no_hl, in0, ImVec2(300.0f, 0.0f), ImVec2(540.0f, 160.0f));
    gui.end_frame();

    io.AddMousePosEvent(330.0f, 30.0f);
    gui.new_frame();
    int vtx_no_hl = 0;
    const caliper_ui::UiPanelDrawOutput out_no =
        draw_host_frame(host_no_hl, in1, ImVec2(300.0f, 0.0f), ImVec2(540.0f, 160.0f), &vtx_no_hl);
    gui.end_frame();
    REQUIRE(out_no.error.ok());
    REQUIRE(out_no.hover_writes.size() == 1);
    CHECK(vtx_auto > vtx_no_hl);

    io.AddMousePosEvent(390.0f, 30.0f);
    gui.new_frame();
    int mark_vtx_no_hl = 0;
    const caliper_ui::UiPanelDrawOutput out_mark_no =
        draw_host_frame(host_no_hl, in3, ImVec2(300.0f, 0.0f), ImVec2(540.0f, 160.0f), &mark_vtx_no_hl);
    gui.end_frame();
    REQUIRE(out_mark_no.error.ok());
    REQUIRE(out_mark_no.hover_writes.size() == 1);
    CHECK(mark_vtx_auto > mark_vtx_no_hl);
}

TEST_CASE("linked picks: source-bound plot.scatter, plot.bars, and ui.image zero-lag hover and highlight") {
    HeadlessImGui gui;

    // 4 points in (4, 2) f32 tensor: (0, 0), (1, 1), (2, 2), (3, 3)
    const std::vector<float> pts = {
        0.0f, 0.0f,
        1.0f, 1.0f,
        2.0f, 2.0f,
        3.0f, 3.0f,
    };
    // 4x2 grayscale image tensor (8 texels)
    const std::vector<float> img = {
        0.1f, 0.2f, 0.3f, 0.4f,
        0.5f, 0.6f, 0.7f, 0.8f,
    };

    auto attach_sources = [&](caliper_ui::UiFrameInput& in) {
        in.slot_to_source["pts_slot"] = "probe_pts";
        in.slot_to_source["img_slot"] = "probe_img";
        in.source_resolver = [&](std::string_view slot, caliper_ui::UiRawSource* out) -> bool {
            if (!out) return false;
            if (slot == "pts_slot" || slot == "probe_pts") {
                *out = caliper_ui::UiRawSource{};
                out->source_id = "probe_pts";
                out->serial = 1;
                out->dtype = caliper_ui::UiRawDType::f32;
                out->shape = {4, 2};
                out->data = reinterpret_cast<const std::uint8_t*>(pts.data());
                out->byte_len = pts.size() * sizeof(float);
                return true;
            }
            if (slot == "img_slot" || slot == "probe_img") {
                *out = caliper_ui::UiRawSource{};
                out->source_id = "probe_img";
                out->serial = 2;
                out->dtype = caliper_ui::UiRawDType::f32;
                out->shape = {2, 4};
                out->data = reinterpret_cast<const std::uint8_t*>(img.data());
                out->byte_len = img.size() * sizeof(float);
                return true;
            }
            return false;
        };
    };

    const std::string src_scatter = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if plot.begin("Scatter", { width = 260, height = 200, x_min = -0.5, x_max = 3.5, y_min = -0.5, y_max = 3.5, legend = false }) then
            plot.scatter("s", "pts_slot", { x = 1, y = 2, marker_size = 6 })
            local px, py = plot.plot_to_pixels(2.0, 2.0)
            state.set("p2x", px)
            state.set("p2y", py)
            plot.finish()
        end
    end,
}
)luau";

    caliper_ui::UiPanelHost host_scatter;
    host_scatter.set_piece("sc", "h_sc", src_scatter);

    // Frame 1: locate screen position of row 2 (2.0, 2.0).
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
    gui.new_frame();
    caliper_ui::UiFrameInput in1;
    in1.panel_id = "plot_panel";
    in1.width = 300.0f;
    in1.height = 240.0f;
    in1.frame = 1;
    attach_sources(in1);
    const caliper_ui::UiPanelDrawOutput out1 =
        draw_host_frame(host_scatter, in1, ImVec2(0.0f, 0.0f), ImVec2(300.0f, 240.0f));
    gui.end_frame();
    REQUIRE_MESSAGE(out1.error.ok(), out1.error.code << ": " << out1.error.message);

    double p2x = 0.0, p2y = 0.0;
    for (const auto& sw : out1.state_writes) {
        if (sw.id == "p2x") p2x = sw.value.get<double>();
        if (sw.id == "p2y") p2y = sw.value.get<double>();
    }
    REQUIRE(p2x > 10.0);
    REQUIRE(p2y > 10.0);

    // Frame 2: move mouse directly onto point 2 -> zero-lag hover in canonical space "probe_pts", key = 2!
    io.AddMousePosEvent(static_cast<float>(p2x), static_cast<float>(p2y));
    gui.new_frame();
    caliper_ui::UiFrameInput in2 = in1;
    in2.frame = 2;
    const caliper_ui::UiPanelDrawOutput out2 =
        draw_host_frame(host_scatter, in2, ImVec2(0.0f, 0.0f), ImVec2(300.0f, 240.0f));
    gui.end_frame();

    REQUIRE(out2.error.ok());
    REQUIRE(!out2.hover_writes.empty());
    CHECK(out2.hover_writes.back().space == "probe_pts");
    REQUIRE(out2.hover_writes.back().pick.has_value());
    CHECK(out2.hover_writes.back().pick->key == caliper_ui::UiPickKey::from_int(2));

    // Frame 3+: ui.image hover + click on texel (x=2, y=1) of 4x2 image -> key = 1*4 + 2 = 6 in "probe_img".
    const std::string src_img = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        ui.image("img0", "img_slot", { width = 160, height = 80, selectable = true })
    end,
}
)luau";
    caliper_ui::UiPanelHost host_img;
    host_img.set_piece("im", "h_im", src_img);

    caliper_ui::UiFrameInput in3 = in1;
    in3.panel_id = "img_panel";
    // Warmup 1 frame to register host_img's child window.
    io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
    gui.new_frame();
    in3.frame = 3;
    draw_host_frame(host_img, in3, ImVec2(0.0f, 0.0f), ImVec2(300.0f, 240.0f));
    gui.end_frame();

    // Image sits at (0..160, 0..80): each texel is 40x40; texel (2, 1) center is (100, 60).
    io.AddMousePosEvent(100.0f, 60.0f);
    gui.new_frame();
    in3.frame = 4;
    const caliper_ui::UiPanelDrawOutput out3_hov =
        draw_host_frame(host_img, in3, ImVec2(0.0f, 0.0f), ImVec2(300.0f, 240.0f));
    gui.end_frame();

    REQUIRE(out3_hov.error.ok());
    REQUIRE(!out3_hov.hover_writes.empty());
    CHECK(out3_hov.hover_writes.back().space == "probe_img");
    REQUIRE(out3_hov.hover_writes.back().pick.has_value());
    CHECK(out3_hov.hover_writes.back().pick->key == caliper_ui::UiPickKey::from_int(6));

    // Press + release clicks texel 6.
    io.AddMouseButtonEvent(0, true);
    gui.new_frame();
    in3.frame = 5;
    draw_host_frame(host_img, in3, ImVec2(0.0f, 0.0f), ImVec2(300.0f, 240.0f));
    gui.end_frame();
    io.AddMouseButtonEvent(0, false);
    gui.new_frame();
    in3.frame = 6;
    const caliper_ui::UiPanelDrawOutput out3_clk =
        draw_host_frame(host_img, in3, ImVec2(0.0f, 0.0f), ImVec2(300.0f, 240.0f));
    gui.end_frame();

    REQUIRE(out3_clk.error.ok());
    REQUIRE(!out3_clk.pick_writes.empty());
    CHECK(out3_clk.pick_writes.back().space == "probe_img");
    CHECK(out3_clk.pick_writes.back().fields.value("key", -1) == 6);
}

TEST_CASE("linked picks: static AST analysis tracks picks.version and key_spaces_used") {
    const std::string src_hl = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local _v = picks.version("probe")
        if scene.begin("s", 100, 100) then
            scene.points("pts", { source = "probe" })
            scene.finish()
        end
        canvas.begin("c", 100, 100)
        canvas.mark(0, 0, 20, 20, { key = 1, key_space = "tiles" })
        canvas.finish()
    end,
}
)luau";

    auto has_str = [](const std::vector<std::string>& v, std::string_view s) {
        return std::find(v.begin(), v.end(), s) != v.end();
    };
    const caliper_ui::UiPieceAnalysis an1 = caliper_ui::analyze_ui_piece(src_hl);
    CHECK(an1.reads_picks == true);
    CHECK(has_str(an1.sources_read, "probe"));
    CHECK(has_str(an1.key_spaces_used, "probe"));
    CHECK(has_str(an1.key_spaces_used, "tiles"));

    const std::string src_disabled = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if plot.begin("p", { width = 100, height = 100 }) then
            plot.scatter("s", "probe", { auto_highlight = false })
            plot.finish()
        end
    end,
}
)luau";

    const caliper_ui::UiPieceAnalysis an2 = caliper_ui::analyze_ui_piece(src_disabled);
    CHECK(an2.reads_picks == false);
    CHECK(has_str(an2.sources_read, "probe"));
    CHECK(!has_str(an2.key_spaces_used, "probe"));
}
