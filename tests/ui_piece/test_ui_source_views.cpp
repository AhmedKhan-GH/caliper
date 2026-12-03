#include <doctest/doctest.h>

#include "caliper_codes.gen.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_limits.h"
#include "ui_piece/ui_vm.h"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

class RecordingSourceBackend final : public caliper_ui::UiBackend {
public:
    struct ImageCall {
        std::string id;
        caliper_ui::UiSourceImageRequest req;
        float disp_w = 0.0f;
        float disp_h = 0.0f;
    };
    struct CanvasImageCall {
        float x = 0.0f, y = 0.0f, w = 0.0f, h = 0.0f;
        caliper_ui::UiSourceImageRequest req;
    };
    struct HeatmapCall {
        std::string label;
        caliper_ui::UiSourceImageRequest req;
        caliper_ui::UiHeatmapOptions opts;
    };
    struct PointsCall {
        std::string id;
        caliper_ui::UiSceneSourcePoints pts;
    };
    struct LinesCall {
        std::string id;
        caliper_ui::UiSceneSourceLines lines;
    };

    std::vector<ImageCall> images;
    std::vector<CanvasImageCall> canvas_images;
    std::vector<HeatmapCall> heatmaps;
    std::vector<PointsCall> points;
    std::vector<LinesCall> lines;
    caliper_ui::UiCanvasInput next_image_input;
    std::vector<std::size_t> line_counts;
    std::vector<const double*> line_xs;
    std::vector<caliper_ui::UiPlotSourcePoints> plots3d;
    std::vector<caliper_ui::UiPlot3DOptions> plot3d_options;
    void plot_scatter3d_source(std::string_view, const caliper_ui::UiPlotSourcePoints& pts,
                               const caliper_ui::UiPlot3DOptions& opts) override {
        plots3d.push_back(pts);
        plot3d_options.push_back(opts);
    }

    void text(std::string_view, bool, bool) override {}
    bool button(std::string_view, float, float) override { return false; }
    std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
    std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
    bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return true; }
    void plot_line(std::string_view, const double* xs, const double*, std::size_t count) override {
        line_counts.push_back(count);
        line_xs.push_back(xs);
    }
    void plot_finish() override {}

    caliper_ui::UiCanvasInput image_source(
        std::string_view id,
        const caliper_ui::UiSourceImageRequest& req,
        float disp_w,
        float disp_h) override {
        images.push_back(ImageCall{std::string(id), req, disp_w, disp_h});
        return next_image_input;
    }

    caliper_ui::UiSourceMarkPick canvas_image_source(
        float x,
        float y,
        float w,
        float h,
        const caliper_ui::UiSourceImageRequest& req) override {
        canvas_images.push_back(CanvasImageCall{x, y, w, h, req});
        return {};
    }

    caliper_ui::UiSourceMarkPick plot_heatmap_source(
        std::string_view label,
        const caliper_ui::UiSourceImageRequest& req,
        const caliper_ui::UiHeatmapOptions& opts) override {
        heatmaps.push_back(HeatmapCall{std::string(label), req, opts});
        return {};
    }

    void scene_points_source(
        std::string_view id,
        const caliper_ui::UiSceneSourcePoints& pts) override {
        points.push_back(PointsCall{std::string(id), pts});
    }

    void scene_lines_source(
        std::string_view id,
        const caliper_ui::UiSceneSourceLines& ln) override {
        lines.push_back(LinesCall{std::string(id), ln});
    }
};

struct HeadlessImguiScope {
    ImGuiContext* prev_imgui = nullptr;
    ImPlotContext* prev_implot = nullptr;
    ImGuiContext* imgui = nullptr;
    ImPlotContext* implot = nullptr;

    HeadlessImguiScope() {
        prev_imgui = ImGui::GetCurrentContext();
        prev_implot = ImPlot::GetCurrentContext();
        imgui = ImGui::CreateContext();
        ImGui::SetCurrentContext(imgui);
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(640.0f, 480.0f);
        io.DeltaTime = 1.0f / 60.0f;
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.ConfigErrorRecoveryEnableAssert = false;
        io.ConfigErrorRecoveryEnableTooltip = false;
        io.ConfigErrorRecoveryEnableDebugLog = false;
        unsigned char* pixels = nullptr;
        int w = 0;
        int h = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
        io.Fonts->SetTexID(static_cast<ImTextureID>(1));
        implot = ImPlot::CreateContext();
        ImPlot::SetCurrentContext(implot);
    }

    ~HeadlessImguiScope() {
        if (implot)
            ImPlot::DestroyContext(implot);
        if (imgui)
            ImGui::DestroyContext(imgui);
        ImGui::SetCurrentContext(prev_imgui);
        ImPlot::SetCurrentContext(prev_implot);
    }

    void begin_frame() {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        ImGui::Begin(
            "##source_view_test",
            nullptr,
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
        ImGui::PopStyleVar();
    }

    void end_frame() {
        ImGui::End();
        ImGui::Render();
        for (ImTextureData* texture : ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates) {
                texture->SetTexID(static_cast<ImTextureID>(reinterpret_cast<std::uintptr_t>(texture)));
                texture->SetStatus(ImTextureStatus_OK);
            }
        }
    }
};

}  // namespace

TEST_CASE("source views: strict typecheck and static sources_read analysis cover all five APIs") {
    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local img = ui.image("act", "act_map", { colormap = "viridis", min = 0.0, max = 1.0, width = 128, height = 128 })
        if img.pick and img.index ~= nil then
            picks.select({
                entity = img.pick.entity,
                space = img.space,
                index = img.index,
                row = img.tex_y,
                column = img.tex_x,
            })
        end

        canvas.begin("cv", 160, 120)
        canvas.image(0, 0, 160, 120, "canvas_map", { colormap = "magma", border = false })
        canvas.finish()

        if plot.begin("hm", { width = 160, height = 120 }) then
            plot.heatmap("map", "hm_map", { colormap = "inferno", min = -1.0, max = 1.0 })
            plot.finish()
        end

        if scene.begin("sc", 200, 160, { camera = "orbit" }) then
            scene.points("pts", {
                source = "cloud_pts",
                x = 1,
                y = 2,
                z = 3,
                color_col = 4,
                size_col = "radius",
                colormap = "turbo",
                vmin = 0.0,
                vmax = 1.0,
                size = 3.0,
            })
            scene.lines("trails", {
                source = "trail_lines",
                x = "px",
                y = "py",
                z = "pz",
                color_col = "energy",
                colormap = "plasma",
                width = 2.0,
                strip = true,
            })
            scene.finish()
        end
    end,
}
)luau";

    const caliper_ui::UiCheckResult chk = caliper_ui::check_and_compile_ui_piece(src);
    CHECK_MESSAGE(chk.ok(), chk.diagnostic.message);

    const caliper_ui::UiPieceAnalysis an = caliper_ui::analyze_ui_piece(src);
    auto has_src = [&](const std::string& s) {
        return std::find(an.sources_read.begin(), an.sources_read.end(), s) != an.sources_read.end();
    };
    CHECK(has_src("act_map"));
    CHECK(has_src("canvas_map"));
    CHECK(has_src("hm_map"));
    CHECK(has_src("cloud_pts"));
    CHECK(has_src("trail_lines"));
    CHECK(an.reads_picks == false);
}

TEST_CASE("source views: large 1024x1024 and 1,000,000-point raw tensors bypass Luau heap" * doctest::test_suite("nightly")) {
    std::vector<float> act_map(1024u * 1024u, 0.5f);
    act_map[0] = 0.0f;
    act_map.back() = 1.0f;

    std::vector<float> cloud(1000000u * 4u, 0.25f);
    cloud[0] = -1.0f;
    cloud[1] = 0.5f;
    cloud[2] = 0.25f;
    cloud[3] = 0.9f;

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.image("act_img", "conv_map", { colormap = "viridis", min = 0.0, max = 1.0, width = 256, height = 256 })
        canvas.begin("cv", 256, 256)
        canvas.image(0, 0, 256, 256, "conv_map", { colormap = "magma", min = 0.0, max = 1.0 })
        canvas.finish()
        if plot.begin("hm_plot", { width = 256, height = 256 }) then
            plot.heatmap("hm", "conv_map", { colormap = "inferno", min = 0.0, max = 1.0 })
            plot.finish()
        end
        if scene.begin("sc", 320, 240, { camera = "orbit" }) then
            scene.points("manifold", {
                source = "manifold",
                x = 1,
                y = 2,
                z = 3,
                color_col = 4,
                colormap = "turbo",
                vmin = 0.0,
                vmax = 1.0,
                size = 2.0,
            })
            scene.lines("ribbon", {
                source = "manifold",
                x = 1,
                y = 2,
                z = 3,
                color_col = 4,
                colormap = "viridis",
                strip = true,
                width = 1.5,
            })
            scene.finish()
        end
    end,
}
)luau";

    caliper_ui::UiVm vm;
    caliper_ui::UiFrameLimits limits;
    // Match the source-view gallery cap, including the resident host modules.
    limits.max_memory_bytes = 2u * 1024u * 1024u;
    REQUIRE_MESSAGE(vm.load(src, limits), vm.diagnostic().message);
    const std::size_t loaded_heap_peak = vm.peak_memory_bytes();

    caliper_ui::UiFrameInput input;
    input.width = 640.0f;
    input.height = 480.0f;
    input.frame = 1;
    input.source_resolver = [&](std::string_view slot, caliper_ui::UiRawSource* out) -> bool {
        if (slot == "conv_map") {
            out->source_id = "live:conv_map";
            out->step = 42;
            out->serial = 7;
            out->dtype = caliper_ui::UiRawDType::f32;
            out->shape = {1024, 1024};
            out->data = reinterpret_cast<const std::uint8_t*>(act_map.data());
            out->byte_len = act_map.size() * sizeof(float);
            return true;
        }
        if (slot == "manifold") {
            out->source_id = "live:manifold";
            out->step = 42;
            out->serial = 9;
            out->dtype = caliper_ui::UiRawDType::f32;
            out->shape = {1000000, 4};
            out->data = reinterpret_cast<const std::uint8_t*>(cloud.data());
            out->byte_len = cloud.size() * sizeof(float);
            return true;
        }
        return false;
    };

    RecordingSourceBackend backend;
    const caliper_ui::UiFrameResult res = vm.frame(input, backend);
    REQUIRE_MESSAGE(res.ok(), res.error.message);

    // The 4 MiB image and 16 MiB point cloud stay outside the Luau heap.
    // Keep the original source-view allowance above the module load baseline.
    CHECK(res.peak_memory_bytes < loaded_heap_peak + 512u * 1024u);
    CHECK(res.peak_memory_bytes <= limits.max_memory_bytes);
    CHECK(res.missing_sources.empty());

    REQUIRE(backend.images.size() == 1);
    CHECK(backend.images[0].req.source.source_id == "live:conv_map");
    CHECK(backend.images[0].req.source.data == reinterpret_cast<const std::uint8_t*>(act_map.data()));
    CHECK(backend.images[0].req.source.byte_len == act_map.size() * sizeof(float));
    CHECK(backend.images[0].req.colormap == "viridis");
    CHECK(backend.images[0].req.min_val == doctest::Approx(0.0));
    CHECK(backend.images[0].req.max_val == doctest::Approx(1.0));

    REQUIRE(backend.canvas_images.size() == 1);
    CHECK(backend.canvas_images[0].req.source.data == reinterpret_cast<const std::uint8_t*>(act_map.data()));
    CHECK(backend.canvas_images[0].req.colormap == "magma");

    REQUIRE(backend.heatmaps.size() == 1);
    CHECK(backend.heatmaps[0].req.source.data == reinterpret_cast<const std::uint8_t*>(act_map.data()));
    CHECK(backend.heatmaps[0].req.colormap == "inferno");

    REQUIRE(backend.points.size() == 1);
    CHECK(backend.points[0].pts.source.source_id == "live:manifold");
    CHECK(backend.points[0].pts.source.data == reinterpret_cast<const std::uint8_t*>(cloud.data()));
    CHECK(backend.points[0].pts.source.shape == std::vector<std::int64_t>{1000000, 4});
    CHECK(backend.points[0].pts.x.index_1based == 1);
    CHECK(backend.points[0].pts.y.index_1based == 2);
    CHECK(backend.points[0].pts.z.index_1based == 3);
    CHECK(backend.points[0].pts.color_col.index_1based == 4);
    CHECK(backend.points[0].pts.colormap == "turbo");
    CHECK(backend.points[0].pts.size == doctest::Approx(2.0f));

    REQUIRE(backend.lines.size() == 1);
    CHECK(backend.lines[0].lines.source.data == reinterpret_cast<const std::uint8_t*>(cloud.data()));
    CHECK(backend.lines[0].lines.strip == true);
    CHECK(backend.lines[0].lines.colormap == "viridis");
}

TEST_CASE("source views: validation rejects mixed source+xs, bad column index, and unknown colormap") {
    caliper_ui::UiRawSource raw;
    std::vector<float> pts = {0.0f, 1.0f, 2.0f, 3.0f};
    raw.source_id = "pts";
    raw.dtype = caliper_ui::UiRawDType::f32;
    raw.shape = {2, 2};
    raw.data = reinterpret_cast<const std::uint8_t*>(pts.data());
    raw.byte_len = pts.size() * sizeof(float);

    caliper_ui::UiFrameInput input;
    input.raw_sources["pts"] = raw;

    {
        const std::string mixed = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("s", 100, 100) then
            scene.points("p", { source = "pts", xs = { 0 }, ys = { 0 } })
            scene.finish()
        end
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE(vm.load(mixed));
        RecordingSourceBackend be;
        const auto res = vm.frame(input, be);
        CHECK_FALSE(res.ok());
        CHECK(res.error.code == caliper_codes::kProgramUiError);
    }

    {
        const std::string bad_col = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("s", 100, 100) then
            scene.points("p", { source = "pts", x = 0, y = 2 })
            scene.finish()
        end
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE(vm.load(bad_col));
        RecordingSourceBackend be;
        const auto res = vm.frame(input, be);
        CHECK_FALSE(res.ok());
        CHECK(res.error.code == caliper_codes::kProgramUiError);
    }

    {
        const std::string bad_cmap = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.image("im", "pts", { colormap = "not_a_real_colormap" })
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE(vm.load(bad_cmap));
        RecordingSourceBackend be;
        const auto res = vm.frame(input, be);
        CHECK_FALSE(res.ok());
        CHECK(res.error.code == caliper_codes::kProgramUiError);
    }

    {
        const std::string missing = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.image("im", "does_not_exist")
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE(vm.load(missing));
        RecordingSourceBackend be;
        const auto res = vm.frame(input, be);
        CHECK(res.ok());
        REQUIRE(res.missing_sources.size() == 1);
        CHECK(res.missing_sources[0].find("does_not_exist") != std::string::npos);
    }
}

TEST_CASE("source views: sources.tensor falls back lazily to source_resolver with kTensorValuesMax cap") {
    std::vector<float> big(caliper_ui::limits::kTensorValuesMax + 100u, 1.5f);
    big[0] = 42.0f;

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local t = sources.tensor("big_slot")
        if t then
            state.set("len", #t.values)
            state.set("first", t.values[1])
            state.set("trunc", t.truncated == true)
        end
    end,
}
)luau";

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().message);

    caliper_ui::UiFrameInput input;
    input.source_resolver = [&](std::string_view slot, caliper_ui::UiRawSource* out) -> bool {
        if (slot != "big_slot")
            return false;
        out->source_id = "big_slot";
        out->dtype = caliper_ui::UiRawDType::f32;
        out->shape = {static_cast<std::int64_t>(big.size())};
        out->data = reinterpret_cast<const std::uint8_t*>(big.data());
        out->byte_len = big.size() * sizeof(float);
        return true;
    };

    RecordingSourceBackend be;
    const auto res = vm.frame(input, be);
    CHECK_FALSE(res.ok());
    CHECK(res.error.code == caliper_codes::kProgramUiOverLimits);
    CHECK(res.state_writes.empty());
    CHECK(res.guard_usage.at("tensor_values").used == big.size());
}

TEST_CASE("source views: headless UiPanelHost CPU fallback renders and emits texel index and space keys") {
    HeadlessImguiScope scope;

    // 8x6 scalar f32 grid where value(r, c) = r * 10 + c.
    constexpr int kW = 8;
    constexpr int kH = 6;
    std::vector<float> grid(static_cast<std::size_t>(kW * kH));
    for (int r = 0; r < kH; ++r) {
        for (int c = 0; c < kW; ++c) {
            grid[static_cast<std::size_t>(r * kW + c)] = static_cast<float>(r * 10 + c);
        }
    }

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local inp = ui.image("grid_img", "conv_map", {
            width = 160,
            height = 120,
            colormap = "viridis",
            min = 0.0,
            max = 57.0,
            border = true,
        })
        if inp.hovered and inp.index ~= nil then
            state.set("hover_tx", inp.tex_x or -1)
            state.set("hover_ty", inp.tex_y or -1)
            state.set("hover_idx", inp.index)
            state.set("hover_space", inp.space or "")
            if inp.hover_pick then
                state.set("hover_val", inp.hover_pick.value or -1)
            end
        end
        if inp.pick then
            picks.select({
                entity = inp.pick.entity,
                space = inp.pick.space,
                index = inp.pick.index,
                row = inp.pick.row,
                column = inp.pick.column,
                value = inp.pick.value,
            })
        end

        canvas.begin("cv", 80, 60)
        canvas.image(0, 0, 80, 60, "conv_map", { colormap = "magma" })
        canvas.finish()

        if plot.begin("hm_plot", { width = 160, height = 120 }) then
            plot.heatmap("map", "conv_map", { colormap = "viridis" })
            plot.finish()
        end
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_piece("test_prog", "hash_1", src);

    caliper_ui::UiFrameInput input;
    input.panel_id = "main";
    input.width = 640.0f;
    input.height = 480.0f;
    input.flush_padding = true;
    input.source_resolver = [&](std::string_view slot, caliper_ui::UiRawSource* out) -> bool {
        if (slot != "conv_map")
            return false;
        out->source_id = "conv_map";
        out->step = 5;
        out->serial = 1;
        out->dtype = caliper_ui::UiRawDType::f32;
        out->shape = {kH, kW};
        out->data = reinterpret_cast<const std::uint8_t*>(grid.data());
        out->byte_len = grid.size() * sizeof(float);
        return true;
    };

    const caliper_ui::UiLookColors look{};
    const ImVec2 pmin(0.0f, 0.0f);
    const ImVec2 pmax(640.0f, 480.0f);

    input.frame = 1;
    scope.begin_frame();
    CHECK(host.draw(pmin, pmax, input, look).loading);
    scope.end_frame();

    // Frame 1: locate image widget rect.
    ImVec2 target_pt(0.0f, 0.0f);
    {
        scope.begin_frame();
        input.frame = 1;
        const caliper_ui::UiPanelDrawOutput out = host.draw(pmin, pmax, input, look);
        scope.end_frame();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        bool found_img = false;
        for (const auto& w : out.widgets) {
            if (w.kind == "image" && w.label == "grid_img") {
                // Aim at center of texel (tx = 3, ty = 2) inside 160x120 (each texel is 20x20).
                target_pt = ImVec2(w.rect[0] + 3.5f * 20.0f, w.rect[1] + 2.5f * 20.0f);
                found_img = true;
                break;
            }
        }
        REQUIRE(found_img);
    }

    // Frame 2: hover and press left mouse button on texel (3, 2).
    {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(target_pt.x, target_pt.y);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        scope.begin_frame();
        input.frame = 2;
        const caliper_ui::UiPanelDrawOutput out = host.draw(pmin, pmax, input, look);
        scope.end_frame();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);

        int hover_tx = -1, hover_ty = -1, hover_idx = -1;
        double hover_val = -1.0;
        std::string hover_space;
        for (const auto& sw : out.state_writes) {
            if (sw.id == "hover_tx") hover_tx = sw.value.get<int>();
            if (sw.id == "hover_ty") hover_ty = sw.value.get<int>();
            if (sw.id == "hover_idx") hover_idx = sw.value.get<int>();
            if (sw.id == "hover_space") hover_space = sw.value.get<std::string>();
            if (sw.id == "hover_val") hover_val = sw.value.get<double>();
        }
        CHECK(hover_tx == 3);
        CHECK(hover_ty == 2);
        CHECK(hover_idx == 2 * kW + 3);
        CHECK(hover_space == "conv_map");
        CHECK(hover_val == doctest::Approx(23.0));
    }

    // Frame 3: release left mouse button -> click pick emits texel index and space.
    {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(target_pt.x, target_pt.y);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        scope.begin_frame();
        input.frame = 3;
        const caliper_ui::UiPanelDrawOutput out = host.draw(pmin, pmax, input, look);
        scope.end_frame();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        REQUIRE(out.pick_write.has_value());
        CHECK(out.pick_write->clear == false);
        CHECK(out.pick_write->fields["entity"].get<std::string>() == "conv_map");
        CHECK(out.pick_write->fields["space"].get<std::string>() == "conv_map");
        CHECK(out.pick_write->fields["index"].get<int>() == 2 * kW + 3);
        CHECK(out.pick_write->fields["row"].get<int>() == 2);
        CHECK(out.pick_write->fields["column"].get<int>() == 3);
        CHECK(out.pick_write->fields["value"].get<double>() == doctest::Approx(23.0));
    }
}

TEST_CASE("source views: scene.points and scene.lines accept omitted x and y columns") {
    std::vector<float> pts = {
        -0.5f, -0.5f,
         0.0f,  0.0f,
         0.5f,  0.5f,
         0.8f, -0.2f,
    };

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("sc_default", 200, 160) then
            scene.points("pts", { source = "s" })
            scene.lines("lns", { source = "s", strip = true })
            scene.finish()
        end
    end,
}
)luau";

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().message);

    caliper_ui::UiFrameInput input;
    input.width = 320.0f;
    input.height = 240.0f;
    input.frame = 1;
    input.source_resolver = [&](std::string_view slot, caliper_ui::UiRawSource* out) -> bool {
        if (slot != "s")
            return false;
        out->source_id = "s";
        out->dtype = caliper_ui::UiRawDType::f32;
        out->shape = {4, 2};
        out->data = reinterpret_cast<const std::uint8_t*>(pts.data());
        out->byte_len = pts.size() * sizeof(float);
        return true;
    };

    RecordingSourceBackend backend;
    const caliper_ui::UiFrameResult res = vm.frame(input, backend);
    REQUIRE_MESSAGE(res.ok(), res.error.message);
    REQUIRE(backend.points.size() == 1);
    CHECK_FALSE(backend.points[0].pts.x.present());
    CHECK_FALSE(backend.points[0].pts.y.present());
    REQUIRE(backend.lines.size() == 1);
    CHECK_FALSE(backend.lines[0].lines.x.present());
    CHECK_FALSE(backend.lines[0].lines.y.present());
}

TEST_CASE("source views: canvas.image emits texel hover and click pick keys and respects selectable") {
    HeadlessImguiScope scope;

    constexpr int kW = 8;
    constexpr int kH = 6;
    std::vector<float> grid(static_cast<std::size_t>(kW * kH));
    for (int r = 0; r < kH; ++r) {
        for (int c = 0; c < kW; ++c) {
            grid[static_cast<std::size_t>(r * kW + c)] = static_cast<float>(r * 10 + c);
        }
    }

    auto run_canvas_case = [&](bool selectable) {
        const std::string src = std::string(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("cv_pick", 160, 120)
        canvas.image(0, 0, 160, 120, "canvas_map", {
            colormap = "magma",
            min = 0.0,
            max = 57.0,
            selectable = )luau") + (selectable ? "true" : "false") + R"luau(,
        })
        canvas.finish()
        local hp = picks.hovered()
        if hp then
            state.set("hp_entity", hp.entity or "")
            state.set("hp_space", hp.space or "")
            state.set("hp_index", hp.index or -1)
            state.set("hp_row", hp.row or -1)
            state.set("hp_col", hp.column or -1)
            state.set("hp_val", hp.value or -1)
        end
    end,
}
)luau";

        caliper_ui::UiPanelHost host;
        host.set_piece(selectable ? "cv_sel" : "cv_nosel", selectable ? "h_sel" : "h_nosel", src);

        caliper_ui::UiFrameInput input;
        input.panel_id = "main";
        input.width = 640.0f;
        input.height = 480.0f;
        input.flush_padding = true;
        input.source_resolver = [&](std::string_view slot, caliper_ui::UiRawSource* out) -> bool {
            if (slot != "canvas_map")
                return false;
            out->source_id = "canvas_map";
            out->step = 9;
            out->serial = 1;
            out->dtype = caliper_ui::UiRawDType::f32;
            out->shape = {kH, kW};
            out->data = reinterpret_cast<const std::uint8_t*>(grid.data());
            out->byte_len = grid.size() * sizeof(float);
            return true;
        };

        const caliper_ui::UiLookColors look{};
        const ImVec2 pmin(0.0f, 0.0f);
        const ImVec2 pmax(640.0f, 480.0f);

        input.frame = 1;
        scope.begin_frame();
        CHECK(host.draw(pmin, pmax, input, look).loading);
        scope.end_frame();

        // Frame 1: locate canvas rect.
        ImVec2 target_pt(0.0f, 0.0f);
        {
            ImGuiIO& io = ImGui::GetIO();
            io.AddMousePosEvent(-1000.0f, -1000.0f);
            scope.begin_frame();
            input.frame = 1;
            const caliper_ui::UiPanelDrawOutput out = host.draw(pmin, pmax, input, look);
            scope.end_frame();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            bool found = false;
            for (const auto& w : out.widgets) {
                if (w.kind == "canvas" && w.label == "cv_pick") {
                    // Aim at center of texel (tx = 4, ty = 3) inside 160x120 (each texel is 20x20).
                    target_pt = ImVec2(w.rect[0] + 4.5f * 20.0f, w.rect[1] + 3.5f * 20.0f);
                    found = true;
                    break;
                }
            }
            REQUIRE(found);
        }

        // Frame 2: hover and press on texel (4, 3).
        {
            ImGuiIO& io = ImGui::GetIO();
            io.AddMousePosEvent(target_pt.x, target_pt.y);
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
            scope.begin_frame();
            input.frame = 2;
            const caliper_ui::UiPanelDrawOutput out = host.draw(pmin, pmax, input, look);
            scope.end_frame();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);

            REQUIRE(out.hover_pick.has_value());
            CHECK(out.hover_pick->entity == std::optional<std::string>("canvas_map"));
            CHECK(out.hover_pick->space == std::optional<std::string>("canvas_map"));
            CHECK(out.hover_pick->index == std::optional<std::int64_t>(3 * kW + 4));
            CHECK(out.hover_pick->row == std::optional<std::int64_t>(3));
            CHECK(out.hover_pick->column == std::optional<std::int64_t>(4));
            CHECK(out.hover_pick->value.value_or(-1.0) == doctest::Approx(34.0));

            std::string hp_entity, hp_space;
            int hp_index = -1, hp_row = -1, hp_col = -1;
            double hp_val = -1.0;
            for (const auto& sw : out.state_writes) {
                if (sw.id == "hp_entity") hp_entity = sw.value.get<std::string>();
                if (sw.id == "hp_space") hp_space = sw.value.get<std::string>();
                if (sw.id == "hp_index") hp_index = sw.value.get<int>();
                if (sw.id == "hp_row") hp_row = sw.value.get<int>();
                if (sw.id == "hp_col") hp_col = sw.value.get<int>();
                if (sw.id == "hp_val") hp_val = sw.value.get<double>();
            }
            CHECK(hp_entity == "canvas_map");
            CHECK(hp_space == "canvas_map");
            CHECK(hp_index == 3 * kW + 4);
            CHECK(hp_row == 3);
            CHECK(hp_col == 4);
            CHECK(hp_val == doctest::Approx(34.0));
            CHECK_FALSE(out.pick_write.has_value());
        }

        // Frame 3: release left mouse button -> click pick emitted iff selectable == true.
        {
            ImGuiIO& io = ImGui::GetIO();
            io.AddMousePosEvent(target_pt.x, target_pt.y);
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
            scope.begin_frame();
            input.frame = 3;
            const caliper_ui::UiPanelDrawOutput out = host.draw(pmin, pmax, input, look);
            scope.end_frame();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            REQUIRE(out.hover_pick.has_value());
            if (selectable) {
                REQUIRE(out.pick_write.has_value());
                CHECK(out.pick_write->clear == false);
                CHECK(out.pick_write->fields["entity"].get<std::string>() == "canvas_map");
                CHECK(out.pick_write->fields["space"].get<std::string>() == "canvas_map");
                CHECK(out.pick_write->fields["index"].get<int>() == 3 * kW + 4);
                CHECK(out.pick_write->fields["row"].get<int>() == 3);
                CHECK(out.pick_write->fields["column"].get<int>() == 4);
                CHECK(out.pick_write->fields["value"].get<double>() == doctest::Approx(34.0));
            } else {
                CHECK_FALSE(out.pick_write.has_value());
            }
        }
    };

    run_canvas_case(true);
    run_canvas_case(false);
}

TEST_CASE("source views: plot.heatmap emits texel hover and click pick keys and respects selectable") {
    HeadlessImguiScope scope;

    constexpr int kW = 8;
    constexpr int kH = 6;
    std::vector<float> grid(static_cast<std::size_t>(kW * kH));
    for (int r = 0; r < kH; ++r) {
        for (int c = 0; c < kW; ++c) {
            grid[static_cast<std::size_t>(r * kW + c)] = static_cast<float>(r * 10 + c);
        }
    }

    auto run_heatmap_case = [&](bool selectable) {
        // Target texel (tx = 2, ty = 1): in plot coordinates x in [0, 8], y in [0, 6]
        // where row 0 is at y = 6 and row 5 is at y = 0, center of (tx=2, ty=1) is (2.5, 4.5).
        const std::string src = std::string(R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if plot.begin("hm_pick", {
            width = 240,
            height = 180,
            legend = false,
            x_min = 0.0,
            x_max = 8.0,
            y_min = 0.0,
            y_max = 6.0,
        }) then
            plot.heatmap("map", "hm_map", {
                colormap = "viridis",
                min = 0.0,
                max = 57.0,
                selectable = )luau") + (selectable ? "true" : "false") + R"luau(,
            })
            if ctx.frame == 1 then
                local px, py = plot.plot_to_pixels(2.5, 4.5)
                state.set("target_x", px)
                state.set("target_y", py)
            end
            plot.finish()
        end
        local hp = picks.hovered()
        if hp then
            state.set("hp_entity", hp.entity or "")
            state.set("hp_space", hp.space or "")
            state.set("hp_index", hp.index or -1)
            state.set("hp_row", hp.row or -1)
            state.set("hp_col", hp.column or -1)
            state.set("hp_val", hp.value or -1)
        end
    end,
}
)luau";

        caliper_ui::UiPanelHost host;
        host.set_piece(selectable ? "hm_sel" : "hm_nosel", selectable ? "hm_h1" : "hm_h2", src);

        caliper_ui::UiFrameInput input;
        input.panel_id = "main";
        input.width = 640.0f;
        input.height = 480.0f;
        input.flush_padding = true;
        input.source_resolver = [&](std::string_view slot, caliper_ui::UiRawSource* out) -> bool {
            if (slot != "hm_map")
                return false;
            out->source_id = "hm_map";
            out->step = 11;
            out->serial = 2;
            out->dtype = caliper_ui::UiRawDType::f32;
            out->shape = {kH, kW};
            out->data = reinterpret_cast<const std::uint8_t*>(grid.data());
            out->byte_len = grid.size() * sizeof(float);
            return true;
        };

        const caliper_ui::UiLookColors look{};
        const ImVec2 pmin(0.0f, 0.0f);
        const ImVec2 pmax(640.0f, 480.0f);

        input.frame = 1;
        scope.begin_frame();
        CHECK(host.draw(pmin, pmax, input, look).loading);
        scope.end_frame();

        // Frame 1: capture screen coordinates of texel (tx = 2, ty = 1).
        ImVec2 target_pt(0.0f, 0.0f);
        {
            ImGuiIO& io = ImGui::GetIO();
            io.AddMousePosEvent(-1000.0f, -1000.0f);
            scope.begin_frame();
            input.frame = 1;
            const caliper_ui::UiPanelDrawOutput out = host.draw(pmin, pmax, input, look);
            scope.end_frame();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            for (const auto& sw : out.state_writes) {
                if (sw.id == "target_x") target_pt.x = static_cast<float>(sw.value.get<double>());
                if (sw.id == "target_y") target_pt.y = static_cast<float>(sw.value.get<double>());
            }
            REQUIRE(target_pt.x > 0.0f);
            REQUIRE(target_pt.y > 0.0f);
        }

        // Frame 2: prime ImPlot AllowOverlap hover ID at texel (2, 1).
        {
            ImGuiIO& io = ImGui::GetIO();
            io.AddMousePosEvent(target_pt.x, target_pt.y);
            scope.begin_frame();
            input.frame = 2;
            const caliper_ui::UiPanelDrawOutput out = host.draw(pmin, pmax, input, look);
            scope.end_frame();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        }

        // Frame 3: hover over texel (2, 1) without clicking -> hover_pick and picks.hovered().
        {
            ImGuiIO& io = ImGui::GetIO();
            io.AddMousePosEvent(target_pt.x, target_pt.y);
            scope.begin_frame();
            input.frame = 3;
            const caliper_ui::UiPanelDrawOutput out = host.draw(pmin, pmax, input, look);
            scope.end_frame();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);

            REQUIRE(out.hover_pick.has_value());
            CHECK(out.hover_pick->entity == std::optional<std::string>("hm_map"));
            CHECK(out.hover_pick->space == std::optional<std::string>("hm_map"));
            CHECK(out.hover_pick->index == std::optional<std::int64_t>(1 * kW + 2));
            CHECK(out.hover_pick->row == std::optional<std::int64_t>(1));
            CHECK(out.hover_pick->column == std::optional<std::int64_t>(2));
            CHECK(out.hover_pick->value.value_or(-1.0) == doctest::Approx(12.0));

            std::string hp_entity, hp_space;
            int hp_index = -1, hp_row = -1, hp_col = -1;
            double hp_val = -1.0;
            for (const auto& sw : out.state_writes) {
                if (sw.id == "hp_entity") hp_entity = sw.value.get<std::string>();
                if (sw.id == "hp_space") hp_space = sw.value.get<std::string>();
                if (sw.id == "hp_index") hp_index = sw.value.get<int>();
                if (sw.id == "hp_row") hp_row = sw.value.get<int>();
                if (sw.id == "hp_col") hp_col = sw.value.get<int>();
                if (sw.id == "hp_val") hp_val = sw.value.get<double>();
            }
            CHECK(hp_entity == "hm_map");
            CHECK(hp_space == "hm_map");
            CHECK(hp_index == 1 * kW + 2);
            CHECK(hp_row == 1);
            CHECK(hp_col == 2);
            CHECK(hp_val == doctest::Approx(12.0));
            CHECK_FALSE(out.pick_write.has_value());
        }

        // Frame 4: press left button on texel (2, 1).
        {
            ImGuiIO& io = ImGui::GetIO();
            io.AddMousePosEvent(target_pt.x, target_pt.y);
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
            scope.begin_frame();
            input.frame = 4;
            const caliper_ui::UiPanelDrawOutput out = host.draw(pmin, pmax, input, look);
            scope.end_frame();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            CHECK_FALSE(out.pick_write.has_value());
        }

        // Frame 5: release left button -> click pick emitted iff selectable == true.
        {
            ImGuiIO& io = ImGui::GetIO();
            io.AddMousePosEvent(target_pt.x, target_pt.y);
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
            scope.begin_frame();
            input.frame = 5;
            const caliper_ui::UiPanelDrawOutput out = host.draw(pmin, pmax, input, look);
            scope.end_frame();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            REQUIRE(out.hover_pick.has_value());
            if (selectable) {
                REQUIRE(out.pick_write.has_value());
                CHECK(out.pick_write->clear == false);
                CHECK(out.pick_write->fields["entity"].get<std::string>() == "hm_map");
                CHECK(out.pick_write->fields["space"].get<std::string>() == "hm_map");
                CHECK(out.pick_write->fields["index"].get<int>() == 1 * kW + 2);
                CHECK(out.pick_write->fields["row"].get<int>() == 1);
                CHECK(out.pick_write->fields["column"].get<int>() == 2);
                CHECK(out.pick_write->fields["value"].get<double>() == doctest::Approx(12.0));
            } else {
                CHECK_FALSE(out.pick_write.has_value());
            }
        }
    };

    run_heatmap_case(true);
    run_heatmap_case(false);
}

TEST_CASE("source views: texture and scene guards report attempted sizes and latch across pcall") {
    std::vector<float> data(64, 0.5f);
    caliper_ui::UiFrameInput input;
    input.source_resolver = [&](std::string_view, caliper_ui::UiRawSource* out) {
        out->source_id = "source";
        out->serial = 1;
        out->dtype = caliper_ui::UiRawDType::f32;
        out->shape = {8, 8};
        out->data = reinterpret_cast<const std::uint8_t*>(data.data());
        out->byte_len = data.size() * sizeof(float);
        return true;
    };
    caliper_ui::UiFrameLimits lim;
    std::string script;
    std::string key;
    std::uint64_t attempted = 0;
    SUBCASE("source texture side") {
        lim.max_source_texture_side = 4;
        script = "ui.image('m', 'source')";
        key = "source_texture_side";
        attempted = 8;
    }
    SUBCASE("source texture texels") {
        lim.max_source_texture_texels = 32;
        script = "canvas.begin('c', 80, 80) canvas.image(0, 0, 80, 80, 'source') canvas.finish()";
        key = "source_texture_texels";
        attempted = 64;
    }
    SUBCASE("source scene points") {
        lim.max_source_scene_points = 4;
        script = "scene.begin('s', 80, 80) scene.points('p', {source='source'}) scene.finish()";
        key = "source_scene_points";
        attempted = 8;
    }
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load("return {draw = function(_ctx: UiContext) pcall(function() " + script +
                            " end) end}", lim), vm.diagnostic().message);
    RecordingSourceBackend backend;
    const auto frame = vm.frame(input, backend);
    CHECK(frame.error.code == caliper_codes::kProgramUiOverLimits);
    CHECK(frame.guard_usage.at(key).used == attempted);
    CHECK(frame.guard_usage.at(key).ratio == 2.0);
    CHECK(backend.images.empty());
    CHECK(backend.canvas_images.empty());
    CHECK(backend.points.empty());
}

namespace {
std::size_t check_native_series_lines() {
    const std::string source = R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local bounds = sources.series_bounds("line", true, false)
    assert(bounds ~= nil and bounds.count == 8192)
    assert(bounds.x_min == 1 and bounds.x_max == 8191)
    assert(bounds.y_min == -8191 and bounds.y_max == 0)
    local x, y = sources.series_nearest("line", 123.4)
    assert(x == 123 and y == -123)
    local tx, ty = sources.series_nearest("line", 123.5)
    assert(tx == 124 and ty == -124)
    assert(sources.series_bounds("missing") == nil)
    local ex, ey = sources.series_nearest("empty", 0)
    assert(ex == nil and ey == nil)
    if plot.begin("large") then
        local style: PlotSpec = { color = theme.accent }
        for i = 1, 64 do plot.line(tostring(i), "line", style) end
        plot.finish()
    end
end }
)luau";
    const auto analysis = caliper_ui::analyze_ui_piece(source);
    CHECK(std::find(analysis.sources_read.begin(), analysis.sources_read.end(), "line") != analysis.sources_read.end());
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(source), vm.diagnostic().line, ": ", vm.diagnostic().message);
    caliper_ui::UiFrameInput input;
    auto& line = input.series["line"];
    for (int i = 0; i < 8192; ++i) { line.x.push_back(i); line.y.push_back(-i); }
    input.series["empty"] = {};
    RecordingSourceBackend backend;
    const auto result = vm.frame(input, backend);
    REQUIRE_MESSAGE(result.ok(), result.error.message);
    REQUIRE(backend.line_counts.size() == 64);
    for (std::size_t i = 0; i < backend.line_counts.size(); ++i) {
        CHECK(backend.line_counts[i] == 8192);
        CHECK(backend.line_xs[i] == line.x.data());
    }
    return result.peak_memory_bytes;
}
}  // namespace

TEST_CASE("source views: native series lines preserve capacity and expose finite bounds and nearest samples") {
    check_native_series_lines();
}

TEST_CASE("source views: native series lines keep the Luau heap bounded" * doctest::test_suite("nightly")) {
    // Preserve the existing 2 MiB estimate for this 64-line fixture in the nightly lane.
    CHECK(check_native_series_lines() < 2u * 1024u * 1024u);
}

TEST_CASE("source views: scatter3d forwards raw columns and data refits") {
    const std::string source = R"luau(
--!strict
return { draw = function(ctx: UiContext): ()
    plot.scatter3d("cloud", "positions", { x = "x", y = 2, z = 3, color_col = 4, size_col = 5,
        fit = ctx.frame == 1, width = ctx.width, height = ctx.height, z_label = "depth", size = 6 })
end }
)luau";
    const auto analysis = caliper_ui::analyze_ui_piece(source);
    CHECK(analysis.sources_read == std::vector<std::string>{"positions"});
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(source), vm.diagnostic().line, ": ", vm.diagnostic().message);
    caliper_ui::UiFrameInput input;
    std::vector<float> data(100000 * 5);
    auto& raw = input.raw_sources["positions"];
    raw.dtype = caliper_ui::UiRawDType::f32;
    raw.shape = {100000, 5};
    raw.data = reinterpret_cast<const std::uint8_t*>(data.data());
    raw.byte_len = data.size() * sizeof(float);
    input.width = 640; input.height = 400;
    RecordingSourceBackend backend;
    for (int i = 1; i <= 2; ++i) {
        input.frame = i;
        const auto result = vm.frame(input, backend);
        REQUIRE_MESSAGE(result.ok(), result.error.message);
    }
    REQUIRE(backend.plots3d.size() == 2);
    CHECK(backend.plots3d[0].source.data == raw.data);
    CHECK(backend.plots3d[0].x.name == "x");
    CHECK(backend.plots3d[0].z.index_1based == 3);
    CHECK(backend.plots3d[0].size_col.index_1based == 5);
    CHECK(backend.plot3d_options[0].fit);
    CHECK_FALSE(backend.plot3d_options[1].fit);
    CHECK(backend.plot3d_options[0].z_label == "depth");
}

TEST_CASE("source views: native plots and tables share cumulative guards across pcall") {
    caliper_ui::UiFrameInput input;
    input.series["line"] = {{0, 1, 2}, {0, 1, 2}};
    const std::vector<float> data(9, 0.5f);
    const nlohmann::json rows = {{1, 2}, {2, 3}, {3, 4}};
    auto& raw = input.raw_sources["source"];
    raw.shape = {3, 3};
    raw.data = reinterpret_cast<const std::uint8_t*>(data.data());
    raw.byte_len = data.size() * sizeof(float);
    raw.table_rows = &rows;
    caliper_ui::UiFrameLimits limits;
    limits.max_plot_points = 4;
    limits.max_table_rows = 4;
    std::string call;
    std::string key = "plot_points";
    SUBCASE("source line") { call = "plot.line('line', 'line')"; }
    SUBCASE("source scatter") { call = "plot.scatter('points', 'source')"; }
    SUBCASE("native source scatter") { call = "plot.scatter('points', 'source', {size = 5})"; }
    SUBCASE("source scatter3d") { call = "plot.scatter3d('points', 'source')"; }
    SUBCASE("source table") {
        call = "if ui.begin_table('table', 1) then ui.table_source_rows('source') ui.end_table() end";
        key = "table_rows";
    }
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load("return {draw = function(_ctx: UiContext) " + call +
                           " pcall(function() " + call + " end) end}", limits), vm.diagnostic().message);
    RecordingSourceBackend backend;
    const auto result = vm.frame(input, backend);
    CHECK(result.error.code == caliper_codes::kProgramUiOverLimits);
    REQUIRE(result.guard_usage.count(key) == 1);
    const std::uint64_t reported = key == "table_rows" ? 6 : 3;
    CHECK(result.guard_usage.at(key).used == reported);
    CHECK(result.guard_usage.at(key).limit == 4);
}
