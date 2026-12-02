#include "blueprint_runtime/blueprint_offscreen.h"
#include "live/ui_scene_host.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_limits.h"

#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
#endif

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

caliper_ui::UiFrameLimits bench_limits() {
    caliper_ui::UiFrameLimits lim;
    lim.max_memory_bytes = 256u * 1024u * 1024u;
    lim.max_steps = 50'000'000ull;
    lim.max_frame_ms = 0.0;
    lim.max_widgets = 1'000'000u;
    lim.max_plot_points = 2'000'000u;
    lim.max_heatmap_cells = 2'000'000u;
    lim.max_image_pixels = 2'000'000u;
    lim.max_scene_views = 128u;
    lim.max_scene_points = 2'000'000u;
    return lim;
}

}  // namespace

int main() {
#if !defined(__APPLE__)
    std::printf("bench_ui_gpu requires Apple Metal offscreen backend.\n");
    return 0;
#else
    std::string why;
    auto canvas = caliper_host::BlueprintOffscreen::create(1024, 768, 1.0f, &why);
    if (!canvas) {
        std::fprintf(stderr, "Failed to create offscreen Metal canvas: %s\n", why.c_str());
        return 1;
    }

    auto gfx = caliper_gfx::make_metal_backend(canvas->native_device(), canvas->native_queue());
    if (!gfx) {
        std::fprintf(stderr, "Failed to create Metal gfx backend.\n");
        return 1;
    }

    std::printf("=== Caliper UI Metal GPU Benchmark ===\n");
    const caliper_ui::UiFrameLimits lim = bench_limits();

    auto measure_script = [&](const char* label, const std::string& src) {
        caliper_live_views::UiSceneHost scene_host;
        scene_host.set_backend(gfx.get(), caliper_gfx::shaders::kMetalPrograms);
        caliper_ui::UiPanelHost host;
        host.set_scene_provider(&scene_host);
        host.set_piece(label, "h", src, lim);

        std::vector<uint8_t> rgba;
        caliper_ui::UiFrameInput in;
        in.panel_id = "p";
        in.width = 1024.0f;
        in.height = 768.0f;

        auto draw_once = [&](std::uint64_t frame_num) -> double {
            in.frame = frame_num;
            caliper_ui::UiPanelDrawOutput out;
            const auto t0 = Clock::now();
            const bool ok = canvas->render(
                1,
                [&](const ImRect& area) {
                    out = host.draw(area.Min, area.Max, in, caliper_ui::sternbild_ui_look());
                },
                &rgba,
                &why);
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (!ok || !out.error.ok()) {
                std::fprintf(stderr, "  [err] %s: %s %s\n", label, why.c_str(), out.error.message.c_str());
                return -1.0;
            }
            return ms;
        };

        // Warmup 2 frames (allocates offscreen targets).
        if (draw_once(1) < 0.0 || draw_once(2) < 0.0) {
            canvas->with_context([&] { scene_host.reset(); });
            return;
        }
        std::vector<double> ts;
        for (int i = 0; i < 5; ++i)
            ts.push_back(draw_once(static_cast<std::uint64_t>(i + 3)));
        std::sort(ts.begin(), ts.end());
        std::printf("%-28s median=%7.2f ms  min=%7.2f ms  max=%7.2f ms\n",
                    label, ts[2], ts.front(), ts.back());
        std::fflush(stdout);
        canvas->with_context([&] { scene_host.reset(); });
    };

    for (int views : {4, 8, 16, 24, 32}) {
        const std::string src =
            "local M = {}\n"
            "local xs = { -0.5, 0.0, 0.5 }\n"
            "local ys = { -0.5, 0.5, -0.5 }\n"
            "function M.draw(ctx: UiContext)\n"
            "    for i = 1, " + std::to_string(views) + " do\n"
            "        if (i - 1) % 4 ~= 0 then ui.same_line() end\n"
            "        if scene.begin('vp_' .. tostring(i), 200, 120) then\n"
            "            scene.points('pts', { xs = xs, ys = ys, color = theme.accent, size = 4 })\n"
            "            scene.finish()\n"
            "        end\n"
            "    end\n"
            "end\n"
            "return M\n";
        const std::string name = "metal_scene_views_" + std::to_string(views);
        measure_script(name.c_str(), src);
    }

    // 100,000-point Metal scene.points
    {
        const std::string src =
            "local M = {}\n"
            "local xs: { number } = table.create(100000, 0)\n"
            "local ys: { number } = table.create(100000, 0)\n"
            "for i = 1, 100000 do\n"
            "    xs[i] = ((i % 400) / 200.0) - 1.0\n"
            "    ys[i] = (((i // 400) % 250) / 125.0) - 1.0\n"
            "end\n"
            "function M.draw(ctx: UiContext)\n"
            "    if scene.begin('cloud', 800, 600) then\n"
            "        scene.points('p100k', { xs = xs, ys = ys, color = theme.accent, size = 2 })\n"
            "        scene.finish()\n"
            "    end\n"
            "end\n"
            "return M\n";
        measure_script("metal_scene_points_100k", src);
    }

    // 256x256 Metal ui.image (ImTextureData)
    {
        const std::string src =
            "local M = {}\n"
            "local vals: { number } = table.create(65536, 0)\n"
            "for i = 1, 65536 do vals[i] = ((i % 256) + (i // 256)) / 512.0 end\n"
            "function M.draw(ctx: UiContext)\n"
            "    ui.image('map256', vals, 256, 256, { width = 512, height = 512, colormap = 'viridis' })\n"
            "end\n"
            "return M\n";
        measure_script("metal_image_256x256", src);
    }

    // 256x256 Metal plot.heatmap
    {
        const std::string src =
            "local M = {}\n"
            "local vals: { number } = table.create(65536, 0)\n"
            "for i = 1, 65536 do vals[i] = ((i % 256) + (i // 256)) / 512.0 end\n"
            "function M.draw(ctx: UiContext)\n"
            "    if plot.begin('hm256', { width = 512, height = 512 }) then\n"
            "        plot.heatmap('m', vals, 256, 256, { scale_min = 0, scale_max = 1 })\n"
            "        plot.finish()\n"
            "    end\n"
            "end\n"
            "return M\n";
        measure_script("metal_heatmap_256x256", src);
    }

    return 0;
#endif
}
