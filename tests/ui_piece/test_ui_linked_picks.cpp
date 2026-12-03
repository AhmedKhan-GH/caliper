#include <doctest/doctest.h>

#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_vm.h"
#include "caliper_codes.gen.h"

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
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;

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
    void end_frame() {
        ImGui::Render();
        for (ImTextureData* texture : ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates) {
                texture->SetTexID(static_cast<ImTextureID>(reinterpret_cast<std::uintptr_t>(texture)));
                texture->SetStatus(ImTextureStatus_OK);
            }
        }
    }
};

class NullBackend : public caliper_ui::UiBackend {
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

TEST_CASE("linked picks: key arrays consume the cumulative resource guard through pcall") {
    caliper_ui::UiFrameLimits limits;
    limits.max_resource_elements = 3;
    caliper_ui::UiVm vm;
    REQUIRE(vm.load(R"luau(
return { draw = function(_ctx: UiContext): ()
    picks.select({ keys = {1, 2}, space = "rows" })
    pcall(function() picks.select({ keys = {3, 4}, space = "rows" }) end)
end }
)luau", limits));
    NullBackend backend;
    const auto out = vm.frame({}, backend);
    CHECK(out.error.code == caliper_codes::kProgramUiOverLimits);
    CHECK(out.guard_usage.at("resource_elements").used == 4);
    CHECK(out.pick_writes.empty());
}

TEST_CASE("linked picks: highlight strokes consume vector guards through pcall") {
    HeadlessImGui ui;
    for (std::size_t limit : {2u, 4u}) {
        caliper_ui::UiFrameLimits limits;
        limits.max_vector_primitives = limit;
        caliper_ui::UiPanelHost host;
        host.set_piece("highlight_guard", "highlight_guard", R"luau(
return { draw = function(_ctx: UiContext): ()
    picks.select({ key = 1, space = "rows" })
    canvas.begin("marks", 100, 100)
    pcall(function()
        canvas.rect_filled(10, 10, 40, 40, theme.line, {key = 1, key_space = "rows"})
    end)
    canvas.finish()
end }
)luau", limits);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
        ui.new_frame();
        const auto out = draw_host_frame(host, {}, ImVec2(0, 0), ImVec2(200, 200));
        ui.end_frame();
        if (limit == 2) {
            CHECK(out.error.code == caliper_codes::kProgramUiOverLimits);
            CHECK(out.guard_usage.at("vector_primitives").ratio > 1.0);
        } else {
            CHECK_MESSAGE(out.error.ok(), out.error.message);
            CHECK(out.guard_usage.at("vector_primitives").used == 4);
        }
    }
}

TEST_CASE("linked picks: furniture modules preserve scoped picks and source aliases") {
    HeadlessImGui ui;
    caliper_ui::UiPanelHost host;
    host.set_piece("furniture_picks", "furniture_picks", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    picks.select({key = 1, space = "probe"})
    canvas.begin("furniture", 400, 300)
    class_bars.draw(0, 0, 180, 120, {0.2, 0.8})
    tensor_view.draw("tensor", 200, 0, 180, 120, {1, 2, 3, 4}, {width = 2, height = 2})
    legend.draw(0, 180, 180, {{key = "row", label = "Row"}})
    canvas.rect_filled(220, 180, 40, 40, theme.line, {key = 1, key_space = "probe"})
    canvas.finish()
    local selected = picks.selection("probe")
    assert(selected ~= nil and selected.key == 1 and selected.space == "root")
    assert(picks.version("probe") == 1)
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.slot_to_source["probe"] = "root";
    ui.new_frame();
    const auto out = draw_host_frame(host, input, ImVec2(0, 0), ImVec2(500, 400));
    ui.end_frame();
    REQUIRE_MESSAGE(out.error.ok(), out.error.message);
    REQUIRE(out.pick_writes.size() == 1);
    CHECK(out.pick_writes.front().space == "root");
}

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
    // Upload the image, then promote its complete frame before input arrives.
    io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
    for (int warm = 0; warm < 2; ++warm) {
        gui.new_frame();
        in3.frame = 3 + warm;
        draw_host_frame(host_img, in3, ImVec2(0.0f, 0.0f), ImVec2(300.0f, 240.0f));
        gui.end_frame();
    }

    // Image sits at (0..160, 0..80): each texel is 40x40; texel (2, 1) center is (100, 60).
    io.AddMousePosEvent(100.0f, 60.0f);
    gui.new_frame();
    in3.frame = 5;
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
    in3.frame = 6;
    draw_host_frame(host_img, in3, ImVec2(0.0f, 0.0f), ImVec2(300.0f, 240.0f));
    gui.end_frame();
    io.AddMouseButtonEvent(0, false);
    gui.new_frame();
    in3.frame = 7;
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
    CHECK(an2.highlight_key_spaces.empty());
}

TEST_CASE("linked picks: hover-leave and named-space clears never fall back to legacy hovered or selections") {
    // 1. Existing empty key space (hover-leave frame) must not fall back to legacy input.hovered.
    {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local h_sp = picks.hovered("probe")
        local h_any = picks.hovered()
        local v_sp = picks.version("probe")
        state.set("h_sp_nil", h_sp == nil and 1 or 0)
        state.set("h_any_nil", h_any == nil and 1 or 0)
        state.set("v_sp", v_sp)
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);

        caliper_ui::UiFrameInput in;
        in.panel_id = "panel_a";
        in.width = 240.0f;
        in.height = 180.0f;
        in.frame = 2;
        in.hovered = nlohmann::json::object({{"space", "probe"}, {"key", 7}, {"panel", "panel_a"}, {"version", 1}});
        caliper_ui::UiKeySpaceSnapshot snap;
        snap.version = 2;  // cleared on hover-leave
        in.key_spaces["probe"] = snap;
        in.picks_global_version = 2;

        NullBackend backend;
        const caliper_ui::UiFrameResult res = vm.frame(in, backend);
        REQUIRE_MESSAGE(res.error.ok(), res.error.code << ": " << res.error.message);

        std::map<std::string, double> vals;
        for (const auto& sw : res.state_writes)
            if (sw.value.is_number()) vals[sw.id] = sw.value.get<double>();
        CHECK(vals["h_sp_nil"] == 1.0);
        CHECK(vals["h_any_nil"] == 1.0);
        CHECK(vals["v_sp"] == 2.0);
    }

    // 2. Named-space hover clear and selection clear erase legacy fallbacks on the exact frame.
    {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        picks.hover({ clear = true, space = "probe" })
        local h_sp = picks.hovered("probe")
        local h_any = picks.hovered()

        picks.select({ clear = true, space = "probe" })
        local s_sp = picks.selection("probe")
        local s_panel = picks.selection("panel_a")
        local s_any = picks.selection()

        -- In-frame write followed by named clear in the same space must also return nil.
        picks.select({ key = 9, space = "named_b" })
        picks.select({ clear = true, space = "named_b" })
        local sb_sp = picks.selection("named_b")
        local sb_any = picks.selection()

        state.set("h_sp_nil", h_sp == nil and 1 or 0)
        state.set("h_any_nil", h_any == nil and 1 or 0)
        state.set("s_sp_nil", s_sp == nil and 1 or 0)
        state.set("s_panel_nil", s_panel == nil and 1 or 0)
        state.set("s_any_nil", s_any == nil and 1 or 0)
        state.set("sb_sp_nil", sb_sp == nil and 1 or 0)
        state.set("sb_any_nil", sb_any == nil and 1 or 0)
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);

        caliper_ui::UiFrameInput in;
        in.panel_id = "panel_b";
        in.width = 240.0f;
        in.height = 180.0f;
        in.frame = 3;
        in.hovered = nlohmann::json::object({{"space", "probe"}, {"key", 7}, {"panel", "panel_a"}});
        in.selections = nlohmann::json::object({
            {"panel_a", {{"space", "probe"}, {"key", 7}, {"index", 7}}},
        });
        caliper_ui::UiKeySpaceSnapshot snap;
        caliper_ui::UiPickData pk;
        pk.key = caliper_ui::UiPickKey::from_int(7);
        pk.space = "probe";
        pk.panel = "panel_a";
        pk.version = 1;
        snap.hovered = pk;
        snap.selection = pk;
        snap.version = 1;
        in.key_spaces["probe"] = snap;
        in.picks_global_version = 1;

        NullBackend backend;
        const caliper_ui::UiFrameResult res = vm.frame(in, backend);
        REQUIRE_MESSAGE(res.error.ok(), res.error.code << ": " << res.error.message);

        std::map<std::string, double> vals;
        for (const auto& sw : res.state_writes)
            if (sw.value.is_number()) vals[sw.id] = sw.value.get<double>();
        CHECK(vals["h_sp_nil"] == 1.0);
        CHECK(vals["h_any_nil"] == 1.0);
        CHECK(vals["s_sp_nil"] == 1.0);
        CHECK(vals["s_panel_nil"] == 1.0);
        CHECK(vals["s_any_nil"] == 1.0);
        CHECK(vals["sb_sp_nil"] == 1.0);
        CHECK(vals["sb_any_nil"] == 1.0);
    }
}

TEST_CASE("linked picks: Mark A -> empty and Mark A -> Mark B clear stale same-panel highlights on exact frame") {
    HeadlessImGui gui;

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("two_marks", 220, 120)
        canvas.rect_filled(10, 10, 50, 50, theme.plate, { key = "a", key_space = "probe", auto_highlight = true })
        canvas.rect_filled(110, 10, 50, 50, theme.plate, { key = "b", key_space = "probe", auto_highlight = true })
        canvas.finish()
        local h = picks.hovered("probe")
        state.set("hov", (h and typeof(h.key) == "string") and h.key or "nil")
        state.set("ver", picks.version("probe"))
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_piece("same_panel_hl", "h_same_panel_hl", src);

    ImGuiIO& io = ImGui::GetIO();
    caliper_ui::UiFrameInput base;
    base.panel_id = "panel_a";
    base.width = 240.0f;
    base.height = 160.0f;

    // Frame 0: idle baseline (no hover highlight).
    io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
    gui.new_frame();
    int vtx_idle = 0;
    base.frame = 0;
    const auto out0 = draw_host_frame(host, base, ImVec2(0.0f, 0.0f), ImVec2(240.0f, 160.0f), &vtx_idle);
    gui.end_frame();
    REQUIRE(out0.error.ok());

    // Frame 1: hover Mark A (x=35, y=35).
    io.AddMousePosEvent(35.0f, 35.0f);
    gui.new_frame();
    int vtx_a = 0;
    caliper_ui::UiFrameInput in1 = base;
    in1.frame = 1;
    const auto out1 = draw_host_frame(host, in1, ImVec2(0.0f, 0.0f), ImVec2(240.0f, 160.0f), &vtx_a);
    gui.end_frame();
    REQUIRE(out1.error.ok());
    CHECK(vtx_a > vtx_idle);
    REQUIRE(out1.hover_writes.size() == 1);
    REQUIRE(out1.hover_writes[0].pick.has_value());
    CHECK(out1.hover_writes[0].pick->key == caliper_ui::UiPickKey::from_string("a"));

    // Build Frame 2 read snapshot the same way BlueprintRuntime / WebUiPieceController do:
    // omit panel_a's prior implicit hover from key_spaces["probe"].hovered, keep in prior_implicit_hovers.
    caliper_ui::UiFrameInput in2 = base;
    in2.frame = 2;
    caliper_ui::UiKeySpaceSnapshot committed;
    committed.version = 1;
    in2.key_spaces["probe"] = committed;
    in2.prior_implicit_hovers["probe"] = *out1.hover_writes[0].pick;
    in2.picks_global_version = 1;

    // Frame 2: move to EMPTY SPACE inside panel_a (x=85, y=35) -> Mark A cleared & picks.hovered() == nil!
    io.AddMousePosEvent(85.0f, 35.0f);
    gui.new_frame();
    int vtx_empty = 0;
    const auto out2 = draw_host_frame(host, in2, ImVec2(0.0f, 0.0f), ImVec2(240.0f, 160.0f), &vtx_empty);
    gui.end_frame();
    REQUIRE(out2.error.ok());
    CHECK(out2.hover_writes.empty());
    CHECK(vtx_empty == vtx_idle);
    {
        std::map<std::string, nlohmann::json> vals;
        for (const auto& sw : out2.state_writes) vals[sw.id] = sw.value;
        CHECK(vals["hov"] == "nil");
    }

    // Frame 3: direct transition Mark A -> Mark B (x=135, y=35) with Mark A in prior_implicit_hovers ->
    // ONLY Mark B highlights (vertex count equals single-mark vtx_a, not double-mark!).
    io.AddMousePosEvent(135.0f, 35.0f);
    gui.new_frame();
    int vtx_b_from_a = 0;
    caliper_ui::UiFrameInput in3 = in2;
    in3.frame = 3;
    const auto out3 = draw_host_frame(host, in3, ImVec2(0.0f, 0.0f), ImVec2(240.0f, 160.0f), &vtx_b_from_a);
    gui.end_frame();
    REQUIRE(out3.error.ok());
    CHECK(vtx_b_from_a == vtx_a);
    {
        std::map<std::string, nlohmann::json> vals;
        for (const auto& sw : out3.state_writes) vals[sw.id] = sw.value;
        CHECK(vals["hov"] == "b");
        CHECK(vals["ver"] == 2.0);
    }

    // Frame 4: stationary pointer on Mark B keeps version constant at 2.
    caliper_ui::UiFrameInput in4 = base;
    in4.frame = 4;
    caliper_ui::UiKeySpaceSnapshot committed_b;
    committed_b.version = 2;
    in4.key_spaces["probe"] = committed_b;
    REQUIRE(!out3.hover_writes.empty());
    REQUIRE(out3.hover_writes.back().pick.has_value());
    in4.prior_implicit_hovers["probe"] = *out3.hover_writes.back().pick;
    in4.picks_global_version = 2;

    gui.new_frame();
    const auto out4 = draw_host_frame(host, in4, ImVec2(0.0f, 0.0f), ImVec2(240.0f, 160.0f));
    gui.end_frame();
    REQUIRE(out4.error.ok());
    {
        std::map<std::string, nlohmann::json> vals;
        for (const auto& sw : out4.state_writes) vals[sw.id] = sw.value;
        CHECK(vals["hov"] == "b");
        CHECK(vals["ver"] == 2.0);
    }
}

TEST_CASE("linked picks: two overlapping keyed marks under stationary pointer coalesce and keep version constant across 3 frames") {
    HeadlessImGui gui;

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("overlap", 160, 120)
        canvas.rect_filled(10, 10, 60, 60, theme.plate, { key = "under", key_space = "probe" })
        canvas.rect_filled(10, 10, 60, 60, theme.accent, { key = "top", key_space = "probe" })
        canvas.finish()
        local h = picks.hovered("probe")
        state.set("hov_key", (h and typeof(h.key) == "string") and h.key or "nil")
        state.set("sp_ver", picks.version("probe"))
        state.set("gl_ver", picks.version())
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_piece("overlap_marks", "h_overlap", src);

    ImGuiIO& io = ImGui::GetIO();
    // Warmup 1 idle frame.
    io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
    caliper_ui::UiFrameInput in_warm;
    in_warm.panel_id = "p_overlap";
    in_warm.width = 200.0f;
    in_warm.height = 160.0f;
    in_warm.frame = 0;
    gui.new_frame();
    draw_host_frame(host, in_warm, ImVec2(0.0f, 0.0f), ImVec2(200.0f, 160.0f));
    gui.end_frame();

    // Simulate committed host key-space store across 3 stationary frames on (40, 40).
    std::map<std::string, caliper_ui::UiKeySpaceSnapshot> committed_spaces;
    std::uint64_t committed_global_ver = 0;
    std::uint64_t committed_next_seq = 0;

    auto commit_hovers = [&](const std::vector<caliper_ui::UiHoverWrite>& hws) {
        std::vector<const caliper_ui::UiHoverWrite*> ordered;
        for (const auto& hw : hws) {
            if (!hw.explicit_write && !hw.clear) {
                const std::string sp = hw.space.empty() ? std::string("default") : hw.space;
                bool replaced = false;
                for (std::size_t j = ordered.size(); j > 0; --j) {
                    if (ordered[j - 1]->explicit_write || ordered[j - 1]->clear) break;
                    const std::string psp = ordered[j - 1]->space.empty() ? std::string("default") : ordered[j - 1]->space;
                    if (psp == sp) {
                        ordered[j - 1] = &hw;
                        replaced = true;
                        break;
                    }
                }
                if (!replaced) ordered.push_back(&hw);
            } else {
                ordered.push_back(&hw);
            }
        }
        for (const auto* hwp : ordered) {
            if (hwp->clear || !hwp->pick.has_value()) continue;
            const std::string sp = hwp->space.empty() ? std::string("default") : hwp->space;
            auto& snap = committed_spaces[sp];
            if (!snap.hovered.has_value() || snap.hovered->key != hwp->pick->key) {
                ++snap.version;
                ++committed_global_ver;
                snap.hover_seq = ++committed_next_seq;
            }
            caliper_ui::UiPickData pk = *hwp->pick;
            pk.version = snap.version;
            snap.hovered = std::move(pk);
        }
    };

    io.AddMousePosEvent(40.0f, 40.0f);
    for (int frame = 1; frame <= 3; ++frame) {
        caliper_ui::UiFrameInput in = in_warm;
        in.frame = static_cast<std::uint64_t>(frame);
        in.key_spaces = committed_spaces;
        for (auto& [sp, snap] : in.key_spaces) {
            if (snap.hovered.has_value()) {
                in.prior_implicit_hovers[sp] = *snap.hovered;
                snap.hovered.reset();
            }
        }
        in.picks_global_version = committed_global_ver;
        in.picks_next_seq = committed_next_seq;

        gui.new_frame();
        const auto out = draw_host_frame(host, in, ImVec2(0.0f, 0.0f), ImVec2(200.0f, 160.0f));
        gui.end_frame();
        REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        // Coalesced inside UiVm to 1 topmost write ("top").
        REQUIRE(out.hover_writes.size() == 1);
        REQUIRE(out.hover_writes[0].pick.has_value());
        CHECK(out.hover_writes[0].pick->key == caliper_ui::UiPickKey::from_string("top"));

        std::map<std::string, nlohmann::json> vals;
        for (const auto& sw : out.state_writes) vals[sw.id] = sw.value;
        CHECK(vals["hov_key"] == "top");
        CHECK(vals["sp_ver"] == 1.0);
        CHECK(vals["gl_ver"] == 1.0);

        commit_hovers(out.hover_writes);
        CHECK(committed_spaces["probe"].version == 1u);
        CHECK(committed_global_ver == 1u);
    }
}

TEST_CASE("linked picks: source-bound ui.image resolves canonical key space when raw source_id is empty") {
    HeadlessImGui gui;

    const std::vector<float> img = {0.1f, 0.2f, 0.3f, 0.4f};
    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.image("img0", "alias_slot", { width = 80, height = 80 })
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_piece("img_alias", "h_img_alias", src);

    caliper_ui::UiFrameInput in;
    in.panel_id = "img_panel";
    in.width = 160.0f;
    in.height = 160.0f;
    in.slot_to_source["alias_slot"] = "canonical_root_img";
    in.source_resolver = [&](std::string_view slot, caliper_ui::UiRawSource* out) -> bool {
        if (!out || slot != "alias_slot") return false;
        *out = caliper_ui::UiRawSource{};
        // Intentionally leave out->source_id empty to exercise slot_to_source fallback.
        out->serial = 1;
        out->dtype = caliper_ui::UiRawDType::f32;
        out->shape = {2, 2};
        out->data = reinterpret_cast<const std::uint8_t*>(img.data());
        out->byte_len = img.size() * sizeof(float);
        return true;
    };

    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
    for (int warm = 0; warm < 2; ++warm) {
        gui.new_frame();
        in.frame = warm;
        draw_host_frame(host, in, ImVec2(0.0f, 0.0f), ImVec2(160.0f, 160.0f));
        gui.end_frame();
    }

    io.AddMousePosEvent(20.0f, 20.0f);
    gui.new_frame();
    in.frame = 2;
    const auto out = draw_host_frame(host, in, ImVec2(0.0f, 0.0f), ImVec2(160.0f, 160.0f));
    gui.end_frame();
    REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
    REQUIRE(!out.hover_writes.empty());
    CHECK(out.hover_writes.back().space == "canonical_root_img");
}

TEST_CASE("linked picks: invalid mark key values raise Lua errors across plot, canvas, and scene") {
    struct InvalidCase {
        const char* name;
        std::string body;
    };
    const std::vector<InvalidCase> cases = {
        {"plot empty string key", R"luau(
            if plot.begin("p", { width = 120, height = 80 }) then
                plot.scatter("s", { 0, 1 }, { 0, 1 }, { key = "" })
                plot.finish()
            end
        )luau"},
        {"plot NaN key", R"luau(
            if plot.begin("p", { width = 120, height = 80 }) then
                plot.bars("b", { 0, 1 }, { 1, 2 }, { key = 0 / 0 })
                plot.finish()
            end
        )luau"},
        {"plot +Inf key", R"luau(
            if plot.begin("p", { width = 120, height = 80 }) then
                plot.scatter("s", { 0, 1 }, { 0, 1 }, { key = math.huge })
                plot.finish()
            end
        )luau"},
        {"canvas empty string key", R"luau(
            canvas.begin("c", 100, 100)
            canvas.rect_filled(0, 0, 20, 20, theme.accent, { key = "" })
            canvas.finish()
        )luau"},
        {"canvas NaN key", R"luau(
            canvas.begin("c", 100, 100)
            canvas.mark(0, 0, 20, 20, { key = 0 / 0 })
            canvas.finish()
        )luau"},
        {"canvas -Inf key", R"luau(
            canvas.begin("c", 100, 100)
            canvas.circle(20, 20, 8, theme.accent, 1.0, { key = -math.huge })
            canvas.finish()
        )luau"},
        {"scene empty string key", R"luau(
            if scene.begin("s", 100, 100) then
                scene.points("pts", { xs = { 0 }, ys = { 0 }, key = "" })
                scene.finish()
            end
        )luau"},
        {"scene NaN key", R"luau(
            if scene.begin("s", 100, 100) then
                scene.lines("lns", { xs = { 0, 1 }, ys = { 0, 1 }, key = 0 / 0 })
                scene.finish()
            end
        )luau"},
        {"scene non-strip bad keys length", R"luau(
            if scene.begin("s", 100, 100) then
                scene.lines("lns", { xs = { 0, 1, 2, 3 }, ys = { 0, 1, 0, 1 }, strip = false, keys = { "a", "b", "c" } })
                scene.finish()
            end
        )luau"},
    };

    class SceneOpenNullBackend final : public caliper_ui::UiBackend {
    public:
        void text(std::string_view, bool, bool) override {}
        bool button(std::string_view, float, float) override { return false; }
        std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
        std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
        bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return true; }
        void plot_line(std::string_view, const double*, const double*, std::size_t) override {}
        void plot_finish() override {}
        bool scene_begin(std::string_view, float, float, const caliper_ui::UiSceneOpts&) override { return true; }
    };

    for (const auto& tc : cases) {
        CAPTURE(tc.name);
        const std::string src = "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n" + tc.body + "\n    end,\n}\n";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        caliper_ui::UiFrameInput in;
        in.panel_id = "err_panel";
        in.width = 200.0f;
        in.height = 160.0f;
        in.frame = 1;
        SceneOpenNullBackend backend;
        const auto res = vm.frame(in, backend);
        CHECK_FALSE(res.error.ok());
    }

    // Valid scene.lines strip=false with N/2 segment keys and N vertex keys both succeed.
    for (const char* valid_body : {
             "if scene.begin(\"s\", 100, 100) then scene.lines(\"lns\", { xs = { 0, 1, 2, 3 }, ys = { 0, 1, 0, 1 }, strip = false, keys = { \"seg0\", \"seg1\" } }); scene.finish() end",
             "if scene.begin(\"s\", 100, 100) then scene.lines(\"lns\", { xs = { 0, 1, 2, 3 }, ys = { 0, 1, 0, 1 }, strip = false, keys = { \"v0\", \"v1\", \"v2\", \"v3\" } }); scene.finish() end",
         }) {
        const std::string src = std::string("--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        ") +
                                valid_body + "\n    end,\n}\n";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        caliper_ui::UiFrameInput in;
        in.panel_id = "ok_panel";
        in.width = 200.0f;
        in.height = 160.0f;
        in.frame = 1;
        SceneOpenNullBackend backend;
        const auto res = vm.frame(in, backend);
        CHECK_MESSAGE(res.error.ok(), res.error.code << ": " << res.error.message);
    }
}

TEST_CASE("linked picks: AST analysis scopes hover vs selection reads and explicit space names") {
    auto has_str = [](const std::vector<std::string>& v, std::string_view s) {
        return std::find(v.begin(), v.end(), s) != v.end();
    };

    const std::string src_sel_named = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local s = picks.selection("space_b")
        ui.text(s and "sel" or "none")
    end,
}
)luau";
    const auto an_sel = caliper_ui::analyze_ui_piece(src_sel_named);
    CHECK(an_sel.reads_picks == true);
    CHECK(an_sel.reads_any_hover == false);
    CHECK(an_sel.reads_any_selection == false);
    CHECK(an_sel.hover_spaces_read.empty());
    CHECK(has_str(an_sel.selection_spaces_read, "space_b"));

    const std::string src_hov_named = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local h = picks.hovered("space_a")
        ui.text(h and "hov" or "none")
    end,
}
)luau";
    const auto an_hov = caliper_ui::analyze_ui_piece(src_hov_named);
    CHECK(an_hov.reads_picks == true);
    CHECK(an_hov.reads_any_hover == false);
    CHECK(an_hov.reads_any_selection == false);
    CHECK(has_str(an_hov.hover_spaces_read, "space_a"));
    CHECK(an_hov.selection_spaces_read.empty());

    const std::string src_sel_any = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local s = picks.selection()
        ui.text(s and "sel" or "none")
    end,
}
)luau";
    const auto an_any = caliper_ui::analyze_ui_piece(src_sel_any);
    CHECK(an_any.reads_picks == true);
    CHECK(an_any.reads_any_hover == false);
    CHECK(an_any.reads_any_selection == true);
}

TEST_CASE("mask snapshots expose count version packed bytes and numeric membership") {
    caliper_ui::UiVm vm;
    const auto loaded = vm.load(R"(
--!strict
return { draw = function(_ctx: UiContext): ()
    local count, version = picks.count("source_slot")
    local mask, mask_version = picks.mask("source_slot")
    assert(count == 3 and version == 41 and mask_version == version)
    assert(mask ~= nil and buffer.len(mask) == 9)
    assert(buffer.readu8(mask, 0) == 129)
    assert(buffer.readu8(mask, 8) == 1)
    assert(picks.is_selected(0, "source_slot"))
    assert(picks.is_selected(64, "source_slot"))
    assert(not picks.is_selected(65, "source_slot"))
    assert(not picks.is_selected(-1, "source_slot"))
end }
)");
    REQUIRE_MESSAGE(loaded, vm.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.slot_to_source["source_slot"] = "cloud";
    auto mask = std::make_shared<caliper_pick::MaskSnapshot>();
    mask->count = 3;
    mask->version = 41;
    mask->capacity = 65;
    mask->bits = {129, 0, 1};
    input.key_spaces["cloud"].mask = mask;
    NullBackend backend;
    const auto result = vm.frame(input, backend);
    CHECK_MESSAGE(result.ok(), result.error.message);
}

TEST_CASE("CPU selection replaces a different GPU mask even when its prior key is unchanged") {
    caliper_ui::UiKeySpaceSnapshot snapshot;
    auto mask = std::make_shared<caliper_pick::MaskSnapshot>();
    mask->version = 1;
    mask->capacity = 32;
    mask->count = 1;
    mask->bits = {1u << 7};
    snapshot.mask = mask;
    caliper_ui::UiPickData pick;
    pick.key = caliper_ui::UiPickKey::from_int(3);
    pick.keys = {*pick.key};
    CHECK(snapshot.mask_selection_differs(pick));
    pick.key = caliper_ui::UiPickKey::from_int(7);
    pick.keys = {*pick.key};
    CHECK_FALSE(snapshot.mask_selection_differs(pick));
}

TEST_CASE("explicit clear reaches a GPU mask before its first snapshot arrives") {
    caliper_ui::UiVm vm;
    REQUIRE(vm.load(R"(
--!strict
return {draw = function(_ctx: UiContext): ()
    picks.select(nil)
    picks.hover(nil)
    assert(picks.version("cloud") == 2)
end}
)"));
    caliper_ui::UiFrameInput input;
    auto mask = std::make_shared<caliper_pick::MaskSnapshot>();
    input.key_spaces["cloud"].mask = mask;
    input.key_spaces["cloud"].hover_gpu = true;
    NullBackend backend;
    const auto result = vm.frame(input, backend);
    CHECK_MESSAGE(result.ok(), result.error.message);
}

TEST_CASE("mask exports and sparse CPU masks consume a cumulative byte guard through pcall") {
    for (bool sparse : {false, true}) {
        CAPTURE(sparse);
        caliper_ui::UiFrameLimits limits;
        // Capacity 65 needs 12 packed word bytes or nine export bytes per call.
        // This configured guard admits one call and refuses the second.
        limits.max_pick_mask_bytes = 16;
        caliper_ui::UiVm vm;
        REQUIRE(vm.load(sparse ? R"(
return { draw = function(_ctx)
    picks.select({key = 64, space = "cloud"})
    pcall(function() picks.count("cloud"); picks.count("cloud") end)
end }
)" : R"(
return { draw = function(_ctx)
    pcall(function() picks.mask("cloud"); picks.mask("cloud") end)
end }
)", limits));
        caliper_ui::UiFrameInput input;
        if (!sparse) {
            auto mask = std::make_shared<caliper_pick::MaskSnapshot>();
            mask->capacity = 65;
            mask->bits = {0, 0, 1};
            input.key_spaces["cloud"].mask = mask;
        }
        NullBackend backend;
        const auto result = vm.frame(input, backend);
        CHECK(result.error.code == caliper_codes::kProgramUiOverLimits);
        CHECK(result.guard_usage.at("pick_mask_bytes").used == (sparse ? 24 : 18));
        CHECK(result.pick_writes.empty());
    }
}

TEST_CASE("mask readbacks consume the byte guard without a script buffer export") {
    struct ReadbackBackend : NullBackend {
        std::uint64_t bytes = 0;
        std::uint64_t key_mask_readback_bytes() const override { return bytes; }
        std::shared_ptr<const caliper_pick::MaskSnapshot> key_mask_snapshot(std::string_view) override {
            bytes += 20;
            return std::make_shared<caliper_pick::MaskSnapshot>();
        }
    } backend;
    caliper_ui::UiFrameLimits limits;
    // A 16-byte header plus one four-byte word needs 20 bytes per readback.
    // This configured guard admits one readback and refuses the second.
    limits.max_pick_mask_bytes = 32;
    caliper_ui::UiVm vm;
    REQUIRE(vm.load(R"(
return {draw = function(_ctx)
    pcall(function()
        for _ = 1, 10000 do picks.count("cloud") end
    end)
end}
)", limits));
    const auto result = vm.frame({}, backend);
    CHECK(result.error.code == caliper_codes::kProgramUiOverLimits);
    CHECK(result.guard_usage.at("pick_mask_bytes").used == 40);
    CHECK(vm.collect_garbage_and_recover());
    const auto retry = vm.frame({}, backend);
    CHECK(retry.guard_usage.at("pick_mask_bytes").used == 40);
}
