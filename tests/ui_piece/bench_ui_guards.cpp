#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_gestures.h"
#include "ui_piece/ui_limits.h"
#include "ui_piece/ui_vector.h"
#include "ui_piece/ui_vm.h"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct BenchImGuiContext {
    ImGuiContext* imgui = nullptr;
    ImPlotContext* implot = nullptr;

    BenchImGuiContext() {
        imgui = ImGui::CreateContext();
        implot = ImPlot::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.DisplaySize = ImVec2(1280.0f, 800.0f);
        io.DeltaTime = 1.0f / 60.0f;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures;
        io.ConfigErrorRecoveryEnableAssert = false;
        io.ConfigErrorRecoveryEnableTooltip = false;
        io.ConfigErrorRecoveryEnableDebugLog = false;

        unsigned char* pixels = nullptr;
        int w = 0;
        int h = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
        io.Fonts->SetTexID(static_cast<ImTextureID>(1));
    }

    ~BenchImGuiContext() {
        if (implot)
            ImPlot::DestroyContext(implot);
        if (imgui)
            ImGui::DestroyContext(imgui);
    }

    static void simulate_backend_textures() {
        std::uintptr_t next_id = 100;
        for (ImTextureData* tex : ImGui::GetPlatformIO().Textures) {
            if (!tex)
                continue;
            if (tex->Status == ImTextureStatus_WantCreate) {
                tex->SetTexID(static_cast<ImTextureID>(next_id++));
                tex->SetStatus(ImTextureStatus_OK);
            } else if (tex->Status == ImTextureStatus_WantUpdates) {
                tex->SetStatus(ImTextureStatus_OK);
            } else if (tex->Status == ImTextureStatus_WantDestroy) {
                tex->SetTexID(ImTextureID_Invalid);
                tex->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    }

    void run_frame(const std::function<void()>& draw_fn) {
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(1280.0f, 800.0f);
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(1280.0f, 800.0f));
        if (ImGui::Begin("##bench_root", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground)) {
            draw_fn();
        }
        ImGui::End();
        ImGui::Render();
        simulate_backend_textures();
    }
};

// Realistic scene provider matching UiSceneHost::stage_points CPU work (FNV-1a digest,
// interleaved position packing, RGBA8 color unpacking).
class BenchSceneProvider final : public caliper_ui::UiSceneProvider {
public:
    BeginResult begin_viewport(
        std::string_view /*panel_id*/,
        std::string_view /*viewport_id*/,
        ImVec2 /*rmin*/,
        ImVec2 /*rmax*/,
        const caliper_ui::UiSceneOpts& /*opts*/,
        const caliper_ui::UiCanvasInput& canvas_input,
        const caliper_ui::UiLookColors& /*look*/) override {
        BeginResult r;
        r.ok = true;
        r.input.canvas = canvas_input;
        return r;
    }

    void stage_points(std::string_view /*part_id*/, const caliper_ui::UiScenePoints& pts) override {
        if (pts.count == 0 || !pts.xs || !pts.ys)
            return;
        std::uint64_t h = 14695981039346656037ull;
        auto mix = [&](const void* p, std::size_t n) {
            const auto* b = static_cast<const std::uint8_t*>(p);
            for (std::size_t i = 0; i < n; ++i) {
                h ^= b[i];
                h *= 1099511628211ull;
            }
        };
        mix(pts.xs, pts.count * sizeof(float));
        mix(pts.ys, pts.count * sizeof(float));
        if (pts.zs)
            mix(pts.zs, pts.count * sizeof(float));
        if (pts.colors)
            mix(pts.colors, pts.count * sizeof(std::uint32_t));
        sink_ ^= h;

        const std::size_t comps = pts.zs ? 3u : 2u;
        pos_.resize(pts.count * comps);
        for (std::size_t i = 0; i < pts.count; ++i) {
            pos_[i * comps + 0] = pts.xs[i];
            pos_[i * comps + 1] = pts.ys[i];
            if (pts.zs)
                pos_[i * comps + 2] = pts.zs[i];
        }
        if (pts.colors) {
            cols_.resize(pts.count * 4);
            for (std::size_t i = 0; i < pts.count; ++i) {
                const std::uint32_t c = pts.colors[i];
                cols_[i * 4 + 0] = static_cast<std::uint8_t>(c & 0xffu);
                cols_[i * 4 + 1] = static_cast<std::uint8_t>((c >> 8) & 0xffu);
                cols_[i * 4 + 2] = static_cast<std::uint8_t>((c >> 16) & 0xffu);
                cols_[i * 4 + 3] = static_cast<std::uint8_t>((c >> 24) & 0xffu);
            }
        }
        if (!pos_.empty())
            sink_ ^= static_cast<std::uint64_t>(pos_.back() * 1000.0f);
    }

    void stage_lines(std::string_view part_id, const caliper_ui::UiSceneLines& lines) override {
        caliper_ui::UiScenePoints pts;
        pts.xs = lines.xs;
        pts.ys = lines.ys;
        pts.zs = lines.zs;
        pts.count = lines.count;
        pts.colors = lines.colors;
        stage_points(part_id, pts);
    }

    std::pair<float, float> world_to_pixels(double x, double y, double /*z*/) const override {
        return {static_cast<float>(x), static_cast<float>(y)};
    }
    std::tuple<double, double, double> pixels_to_world(float px, float py, double z) const override {
        return {px, py, z};
    }
    caliper_ui::UiSceneInput finish_viewport(ImDrawList* /*dl*/) override {
        return caliper_ui::UiSceneInput{};
    }
    void abort_viewport() override {}

    volatile std::uint64_t sink_ = 0;
    std::vector<float> pos_;
    std::vector<std::uint8_t> cols_;
};

caliper_ui::UiFrameLimits unbounded_limits() {
    caliper_ui::UiFrameLimits lim;
    lim.max_source_bytes = 64u * 1024u * 1024u;
    lim.max_memory_bytes = 256u * 1024u * 1024u;
    lim.max_steps = 200'000'000ull;
    lim.max_frame_ms = 0.0;
    lim.max_widgets = 10'000'000u;
    lim.max_plot_points = 10'000'000u;
    lim.max_commands = 10'000'000u;
    lim.max_cmd_array_values = 10'000'000u;
    lim.max_canvas_primitives = 10'000'000u;
    lim.max_vector_primitives = 10'000'000u;
    lim.max_vector_path_points = 10'000'000u;
    lim.max_vector_subpaths = 1'000'000u;
    lim.max_vector_transform_depth = 1'000'000u;
    lim.max_heatmap_cells = 10'000'000u;
    lim.max_image_pixels = 10'000'000u;
    lim.max_tensor_values = 10'000'000u;
    lim.max_table_rows = 10'000'000u;
    lim.max_resource_elements = 10'000'000u;
    lim.max_scene_views = 10'000u;
    lim.max_scene_points = 10'000'000u;
    lim.max_anim_channels = 1'048'576u;
    lim.max_area_depth = 32;
    return lim;
}

double median_of(std::vector<double> xs) {
    if (xs.empty())
        return 0.0;
    std::sort(xs.begin(), xs.end());
    return xs[xs.size() / 2];
}

struct BenchResult {
    std::string name;
    std::size_t count_100ms = 0;
    double ms_at_count = 0.0;
    bool hit_ceiling = false;
    std::string note;
};

BenchResult search_budget(
    std::string name,
    std::size_t start_n,
    std::size_t max_n,
    double target_ms,
    const std::function<double(std::size_t)>& measure_ms,
    std::string note = {}) {
    BenchResult res;
    res.name = std::move(name);
    res.note = std::move(note);

    std::size_t lo = 0;
    double lo_ms = 0.0;
    std::size_t hi = start_n;
    double hi_ms = 0.0;

    while (true) {
        hi_ms = measure_ms(hi);
        if (hi_ms < 0.0) {
            res.count_100ms = lo;
            res.ms_at_count = lo_ms;
            res.note += " [error at " + std::to_string(hi) + "]";
            return res;
        }
        if (hi_ms >= target_ms)
            break;
        lo = hi;
        lo_ms = hi_ms;
        if (hi >= max_n) {
            res.count_100ms = hi;
            res.ms_at_count = hi_ms;
            res.hit_ceiling = true;
            return res;
        }
        const std::size_t next = (hi > max_n / 2) ? max_n : (hi * 2);
        if (next == hi) {
            res.count_100ms = hi;
            res.ms_at_count = hi_ms;
            res.hit_ceiling = true;
            return res;
        }
        hi = next;
    }

    if (lo == 0) {
        res.count_100ms = hi;
        res.ms_at_count = hi_ms;
        return res;
    }

    // Binary search for exact count crossing target_ms.
    for (int iter = 0; iter < 6 && hi - lo > 1; ++iter) {
        const std::size_t mid = lo + (hi - lo) / 2;
        const double ms = measure_ms(mid);
        if (ms < 0.0)
            break;
        if (ms >= target_ms) {
            hi = mid;
            hi_ms = ms;
        } else {
            lo = mid;
            lo_ms = ms;
        }
    }

    res.count_100ms = lo;
    res.ms_at_count = lo_ms;
    return res;
}

double run_panel_median_ms(
    BenchImGuiContext& ctx,
    caliper_ui::UiPanelHost& host,
    const caliper_ui::UiFrameInput& input,
    const caliper_ui::UiLookColors& look,
    int samples = 3) {
    // Warmup 1 frame.
    caliper_ui::UiPanelDrawOutput warm;
    ctx.run_frame([&]() {
        warm = host.draw(ImVec2(0.0f, 0.0f), ImVec2(1280.0f, 800.0f), input, look);
    });
    if (!warm.error.ok()) {
        std::fprintf(stderr, "  [err] %s: %s\n", warm.error.code.c_str(), warm.error.message.c_str());
        return -1.0;
    }
    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(samples));
    for (int i = 0; i < samples; ++i) {
        caliper_ui::UiFrameInput f = input;
        f.frame = static_cast<std::uint64_t>(i + 2);
        caliper_ui::UiPanelDrawOutput out;
        const auto t0 = Clock::now();
        ctx.run_frame([&]() {
            out = host.draw(ImVec2(0.0f, 0.0f), ImVec2(1280.0f, 800.0f), f, look);
        });
        const double total_ms = elapsed_ms(t0);
        if (!out.error.ok()) {
            std::fprintf(stderr, "  [err] %s: %s\n", out.error.code.c_str(), out.error.message.c_str());
            return -1.0;
        }
        times.push_back(total_ms);
    }
    return median_of(times);
}

std::string generate_luau_source_of_bytes(std::size_t target_bytes) {
    std::string src;
    src.reserve(target_bytes + 512);
    src += "--!strict\nlocal M = {}\n";
    int idx = 0;
    while (src.size() + 180 < target_bytes) {
        char buf[256];
        std::snprintf(
            buf,
            sizeof buf,
            "local function fn_%d(a: number, b: number): number\n"
            "    local c: number = a * 0.5 + b * 0.25 + %d\n"
            "    if c > 100 then return c - 50 else return c + 1 end\n"
            "end\n",
            idx,
            idx);
        src += buf;
        ++idx;
    }
    src += "function M.draw(ctx: UiContext)\n";
    src += "    local acc: number = ctx.width + ctx.height\n";
    if (idx > 0) {
        src += "    acc = fn_0(acc, 1.0)\n";
        src += "    acc = fn_" + std::to_string(idx - 1) + "(acc, 2.0)\n";
    }
    src += "    ui.text(tostring(acc))\nend\nreturn M\n";
    return src;
}

}  // namespace

int main(int argc, char** argv) {
    const bool calibration_only = argc > 1 && std::string_view(argv[1]) == "--calibration-only";
    const bool extended_only = calibration_only || (argc > 1 && std::string_view(argv[1]) == "--extended-only");
    constexpr double kTargetMs = 100.0;
    BenchImGuiContext ctx;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    const caliper_ui::UiFrameLimits lim = unbounded_limits();
    std::vector<BenchResult> results;

#if defined(__EMSCRIPTEN__)
    const char* platform = "wasm32";
#else
    const char* platform = "mac_arm64";
#endif
    std::printf("=== Caliper UI Guard Benchmark (%s, target=%.1f ms) ===\n", platform, kTargetMs);
    std::fflush(stdout);

    auto record = [&](BenchResult r) {
        std::printf(
            "%-26s count_100ms=%10zu  ms=%7.2f%s  %s\n",
            r.name.c_str(),
            r.count_100ms,
            r.ms_at_count,
            r.hit_ceiling ? " (ceiling)" : "",
            r.note.c_str());
        std::fflush(stdout);
        results.push_back(std::move(r));
    };

    if (!extended_only) {
    // 1. source_bytes (parse + strict typecheck + AST lint + compile at 100 ms & 500 ms)
    {
        auto measure = [](std::size_t bytes) -> double {
            const std::string src = generate_luau_source_of_bytes(bytes);
            std::vector<double> ts;
            for (int i = 0; i < 3; ++i) {
                const auto t0 = Clock::now();
                const auto r = caliper_ui::check_and_compile_ui_piece(src, 0.0, 0);
                const double ms = elapsed_ms(t0);
                if (!r.ok()) {
                    std::fprintf(stderr, "  source check failed: %s\n", r.diagnostic.message.c_str());
                    return -1.0;
                }
                ts.push_back(ms);
            }
            return median_of(ts);
        };
        record(search_budget("source_bytes_100ms", 16384, 2u << 20, 100.0, measure, "parse+typecheck+compile"));
        record(search_budget("source_bytes_500ms", 65536, 4u << 20, 500.0, measure, "static typecheck budget"));
    }

    // 2. memory_bytes (live GC object graph sweep + frame allocation at 100 ms)
    {
        auto measure = [&](std::size_t target_bytes) -> double {
            // Each node is a 4-field table (~192 B in Luau), creating a dense GC object graph
            // that forces full mark-and-sweep traversal when reclaim_if_pressured fires.
            const std::size_t nodes = std::max<std::size_t>(1024, target_bytes / 192u);
            const std::string src =
                "local M = {}\n"
                "local keep: { { a: number, b: number, c: number, d: number } } = {}\n"
                "for i = 1, " + std::to_string(nodes) + " do\n"
                "    keep[i] = { a = i, b = i * 2, c = i * 3, d = i * 4 }\n"
                "end\n"
                "function M.draw(ctx: UiContext)\n"
                "    local t = sources.tensor('gc_trig')\n"
                "    ui.text(tostring(#keep + (t and #t.values or 0)))\n"
                "end\n"
                "return M\n";
            caliper_ui::UiFrameLimits mlim = lim;
            mlim.max_memory_bytes = std::max<std::size_t>(target_bytes * 2 + (32u << 20), 64u << 20);
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_mem", "h", src, mlim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            // Allocate ~1/8th of max_memory_bytes worth of tensor values to trigger full GC sweep.
            const std::size_t trig_n = std::max<std::size_t>(65536, mlim.max_memory_bytes / 256u);
            caliper_ui::UiTensorData td;
            td.shape = {static_cast<std::int64_t>(trig_n)};
            td.dtype = "f32";
            td.values.assign(trig_n, 1.0);
            in.tensors["gc_trig"] = std::move(td);
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        record(search_budget("memory_bytes", 8u << 20, 128u << 20, kTargetMs, measure, "object-graph GC sweep"));
    }

    // 3. steps (Luau loop safepoints at 100 ms)
    {
        std::uint64_t observed_steps = 0;
        auto measure = [&](std::size_t iters) -> double {
            const std::string src =
                "local M = {}\n"
                "function M.draw(ctx: UiContext)\n"
                "    local s: number = 0\n"
                "    for i = 1, " + std::to_string(iters) + " do\n"
                "        s = s + i * 0.5\n"
                "    end\n"
                "    ui.text(tostring(s))\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_steps", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            caliper_ui::UiPanelDrawOutput out;
            ctx.run_frame([&]() {
                out = host.draw(ImVec2(0, 0), ImVec2(1280, 800), in, look);
            });
            observed_steps = out.steps_used;
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        BenchResult r = search_budget("steps", 100'000, 50'000'000, kTargetMs, measure);
        // Re-measure exact steps_used at r.count_100ms
        measure(r.count_100ms);
        r.note = "steps_used=" + std::to_string(observed_steps);
        r.count_100ms = static_cast<std::size_t>(observed_steps);
        record(r);
    }

    // 4. widgets (visible mixed ui.text + ui.button + ui.slider inside viewport)
    {
        auto measure = [&](std::size_t n) -> double {
            const std::size_t groups = std::max<std::size_t>(1, n / 3);
            const std::string src =
                "local M = {}\n"
                "function M.draw(ctx: UiContext)\n"
                "    for i = 1, " + std::to_string(groups) + " do\n"
                "        local gx = ((i - 1) % 10) * 120 + 8\n"
                "        local gy = (((i - 1) // 10) % 24) * 30 + 8\n"
                "        ui.set_cursor_pos(gx, gy)\n"
                "        ui.text('T' .. tostring(i))\n"
                "        ui.set_cursor_pos(gx + 36, gy)\n"
                "        ui.button('B##' .. tostring(i), 28, 18)\n"
                "        ui.set_cursor_pos(gx + 68, gy)\n"
                "        ui.set_next_width(48)\n"
                "        ui.slider('S##' .. tostring(i), 0.5, 0.0, 1.0)\n"
                "    end\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_widgets", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        record(search_budget("widgets", 512, 1'048'576, kTargetMs, measure, "visible text+button+slider"));
    }

    // 5. canvas_primitives (mixed rect_filled + circle_filled + line via Luau)
    {
        auto measure = [&](std::size_t n) -> double {
            const std::size_t groups = std::max<std::size_t>(1, n / 3);
            const std::string src =
                "local M = {}\n"
                "function M.draw(ctx: UiContext)\n"
                "    canvas.begin('c', 800, 600)\n"
                "    local col = theme.accent\n"
                "    for i = 1, " + std::to_string(groups) + " do\n"
                "        local x = (i * 7) % 760\n"
                "        local y = (i * 11) % 560\n"
                "        canvas.rect_filled(x, y, 8, 8, col)\n"
                "        canvas.circle_filled(x + 4, y + 4, 3, col)\n"
                "        canvas.line(x, y, x + 8, y + 8, col, 1)\n"
                "    end\n"
                "    canvas.finish()\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_canvas", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        record(search_budget("canvas_primitives", 4096, 524288, kTargetMs, measure, "rect+circle+line"));
    }

    // 6. vector_primitives (direct C++ VectorSurface)
    {
        auto measure = [&](std::size_t n) -> double {
            std::vector<double> ts;
            for (int run = 0; run < 4; ++run) {
                double ms = 0.0;
                ctx.run_frame([&]() {
                    ImDrawList* dl = ImGui::GetWindowDrawList();
                    caliper_ui::VectorSurface vs;
                    caliper_ui::VectorLimits vl;
                    vl.max_primitives = 2'000'000;
                    vl.max_path_points = 2'000'000;
                    vl.max_subpaths = 200'000;
                    vl.max_transform_depth = 100'000;
                    vs.set_limits(vl);
                    const auto t0 = Clock::now();
                    vs.begin(dl, ImVec2(0, 0), ImVec2(800, 600), ImVec2(0, 0), caliper_ui::VectorPointerScreen{});
                    const std::size_t groups = std::max<std::size_t>(1, n / 3);
                    for (std::size_t i = 0; i < groups; ++i) {
                        const float x = static_cast<float>((i * 7) % 760);
                        const float y = static_cast<float>((i * 11) % 560);
                        vs.rect_filled(x, y, 8.0f, 8.0f, 0xff5294c8u);
                        vs.circle_filled(x + 4.0f, y + 4.0f, 3.0f, 0xff5294c8u);
                        vs.line(x, y, x + 8.0f, y + 8.0f, 0xff5294c8u, 1.0f);
                    }
                    vs.finish();
                    ms = elapsed_ms(t0);
                });
                if (run > 0)
                    ts.push_back(ms);
            }
            return median_of(ts);
        };
        record(search_budget("vector_primitives", 8192, 1'048'576, kTargetMs, measure, "VectorSurface direct"));
    }

    }
    if (!extended_only || calibration_only) {
    // 7. vector_path_points (non-convex wavy closed path fill + stroke)
    {
        auto measure = [&](std::size_t n) -> double {
            std::vector<double> ts;
            for (int run = 0; run < 4; ++run) {
                double ms = 0.0;
                ctx.run_frame([&]() {
                    ImDrawList* dl = ImGui::GetWindowDrawList();
                    caliper_ui::VectorSurface vs;
                    caliper_ui::VectorLimits vl;
                    vl.max_primitives = 1'000'000;
                    vl.max_path_points = 2'000'000;
                    vl.max_subpaths = 200'000;
                    vl.max_transform_depth = 100'000;
                    vs.set_limits(vl);
                    caliper_ui::VectorFrameUsage usage;
                    vs.set_frame_usage(&usage);
                    const auto t0 = Clock::now();
                    vs.begin(dl, ImVec2(0, 0), ImVec2(800, 600), ImVec2(0, 0), caliper_ui::VectorPointerScreen{});
                    vs.begin_path();
                    for (std::size_t i = 0; i < n; ++i) {
                        const float a = static_cast<float>(i) * (6.2831853f / static_cast<float>(n));
                        const float r = 200.0f + 40.0f * std::sin(a * 17.0f);
                        const float x = 400.0f + r * std::cos(a);
                        const float y = 300.0f + r * std::sin(a);
                        if (i == 0)
                            vs.move_to(x, y);
                        else
                            vs.line_to(x, y);
                    }
                    vs.close_path();
                    vs.fill(0xff5294c8u);
                    vs.stroke(0xffdcd7ccu, 1.5f);
                    vs.finish();
                    ms = elapsed_ms(t0);
                });
                if (run > 0)
                    ts.push_back(ms);
            }
            return median_of(ts);
        };
        record(search_budget("vector_path_points", 4096, 1'048'576, kTargetMs, measure, "wavy polygon fill+stroke"));
    }

    }
    if (!extended_only) {
    // 8. vector_subpaths (outer rect + N-1 hole subpaths + fill)
    {
        auto measure = [&](std::size_t n) -> double {
            std::vector<double> ts;
            for (int run = 0; run < 4; ++run) {
                double ms = 0.0;
                ctx.run_frame([&]() {
                    ImDrawList* dl = ImGui::GetWindowDrawList();
                    caliper_ui::VectorSurface vs;
                    caliper_ui::VectorLimits vl;
                    vl.max_primitives = 1'000'000;
                    vl.max_path_points = 2'000'000;
                    vl.max_subpaths = 200'000;
                    vl.max_transform_depth = 100'000;
                    vs.set_limits(vl);
                    const auto t0 = Clock::now();
                    vs.begin(dl, ImVec2(0, 0), ImVec2(800, 600), ImVec2(0, 0), caliper_ui::VectorPointerScreen{});
                    vs.begin_path();
                    vs.move_to(10.0f, 10.0f);
                    vs.line_to(790.0f, 10.0f);
                    vs.line_to(790.0f, 590.0f);
                    vs.line_to(10.0f, 590.0f);
                    vs.close_path();
                    const std::size_t cols = static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(n))));
                    const float step_x = 740.0f / static_cast<float>(std::max<std::size_t>(cols, 1));
                    const float step_y = 540.0f / static_cast<float>(std::max<std::size_t>(cols, 1));
                    const float hw = std::max(0.5f, step_x * 0.35f);
                    const float hh = std::max(0.5f, step_y * 0.35f);
                    for (std::size_t i = 1; i < n; ++i) {
                        const std::size_t r = (i - 1) / cols;
                        const std::size_t c = (i - 1) % cols;
                        const float x0 = 25.0f + static_cast<float>(c) * step_x;
                        const float y0 = 25.0f + static_cast<float>(r) * step_y;
                        vs.move_to(x0, y0);
                        vs.line_to(x0, y0 + hh);
                        vs.line_to(x0 + hw, y0 + hh);
                        vs.line_to(x0 + hw, y0);
                        vs.close_path();
                    }
                    vs.fill(0xff5294c8u);
                    vs.finish();
                    ms = elapsed_ms(t0);
                });
                if (run > 0)
                    ts.push_back(ms);
            }
            return median_of(ts);
        };
        record(search_budget("vector_subpaths", 64, 16384, kTargetMs, measure, "holes+bridging fill"));
    }

    // 9. vector_transform_depth (nested push_transform + translate/rotate + rect + pop_transform)
    {
        auto measure = [&](std::size_t depth) -> double {
            const std::string src =
                "local M = {}\n"
                "function M.draw(ctx: UiContext)\n"
                "    canvas.begin('c', 800, 600)\n"
                "    local col = theme.accent\n"
                "    for i = 1, " + std::to_string(depth) + " do\n"
                "        canvas.push_transform()\n"
                "        canvas.translate(0.1, 0.1)\n"
                "        canvas.rotate(0.001)\n"
                "        canvas.rect_filled(0, 0, 2, 2, col)\n"
                "    end\n"
                "    for i = 1, " + std::to_string(depth) + " do\n"
                "        canvas.pop_transform()\n"
                "    end\n"
                "    canvas.finish()\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_xform", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        record(search_budget("vector_transform_depth", 256, 524288, kTargetMs, measure, "nested push+draw+pop"));
    }

    // 10. plot_points (ImPlot::PlotLine via Luau)
    {
        auto measure = [&](std::size_t n) -> double {
            const std::string src =
                "local M = {}\n"
                "local xs: { number } = table.create(" + std::to_string(n) + ", 0)\n"
                "local ys: { number } = table.create(" + std::to_string(n) + ", 0)\n"
                "for i = 1, " + std::to_string(n) + " do xs[i] = i; ys[i] = math.sin(i * 0.01) end\n"
                "function M.draw(ctx: UiContext)\n"
                "    if plot.begin('p', { width = 800, height = 400 }) then\n"
                "        plot.line('s', xs, ys)\n"
                "        plot.finish()\n"
                "    end\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_plot", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        record(search_budget("plot_points", 32768, 1'048'576, kTargetMs, measure, "plot.line"));
    }

    // 11. heatmap_cells (ImPlot::PlotHeatmap via Luau)
    {
        int last_vtx = 0;
        auto measure = [&](std::size_t cells) -> double {
            const std::size_t side = std::max<std::size_t>(1, static_cast<std::size_t>(std::round(std::sqrt(static_cast<double>(cells)))));
            const std::size_t actual = side * side;
            const std::string src =
                "local M = {}\n"
                "local vals: { number } = table.create(" + std::to_string(actual) + ", 0)\n"
                "for i = 1, " + std::to_string(actual) + " do vals[i] = (i % 257) / 256.0 end\n"
                "function M.draw(ctx: UiContext)\n"
                "    if plot.begin('h', { width = 600, height = 600, x_min = 0, x_max = " +
                std::to_string(side) + ", y_min = 0, y_max = " + std::to_string(side) + " }) then\n"
                "        plot.heatmap('m', vals, " + std::to_string(side) + ", " + std::to_string(side) +
                ", { scale_min = 0, scale_max = 1 })\n"
                "        plot.finish()\n"
                "    end\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_heatmap", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            const double ms = run_panel_median_ms(ctx, host, in, look, 3);
            if (ImDrawData* dd = ImGui::GetDrawData())
                last_vtx = dd->TotalVtxCount;
            return ms;
        };
        const double ms_256 = measure(65536);
        const int vtx_256 = last_vtx;
        BenchResult r = search_budget("heatmap_cells", 16384, 1'048'576, kTargetMs, measure);
        char note[96];
        std::snprintf(note, sizeof note, "256x256=%.2f ms (vtx=%d)", ms_256, vtx_256);
        r.note = note;
        record(r);
    }

    // 12. image_pixels (ui.image with ImTextureData fast path)
    {
        auto measure = [&](std::size_t pixels) -> double {
            const std::size_t side = std::max<std::size_t>(1, static_cast<std::size_t>(std::round(std::sqrt(static_cast<double>(pixels)))));
            const std::size_t actual = side * side;
            const std::string src =
                "local M = {}\n"
                "local vals: { number } = table.create(" + std::to_string(actual) + ", 0)\n"
                "for i = 1, " + std::to_string(actual) + " do vals[i] = (i % 251) / 250.0 end\n"
                "function M.draw(ctx: UiContext)\n"
                "    vals[1] = (ctx.frame % 100) / 100.0\n"
                "    ui.image('img', vals, " + std::to_string(side) + ", " + std::to_string(side) +
                ", { width = 512, height = 512, colormap = 'viridis' })\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_image", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        const double ms_256 = measure(65536);
        BenchResult r = search_budget("image_pixels", 65536, 2'097'152, kTargetMs, measure);
        char note[96];
        std::snprintf(note, sizeof note, "256x256=%.2f ms (ImTextureData)", ms_256);
        r.note = note;
        record(r);
    }

    // 13. scene_points (scene.points Luau table decode + stage_points pack/digest)
    {
        BenchSceneProvider scene_provider;
        auto measure = [&](std::size_t n) -> double {
            const std::string src =
                "local M = {}\n"
                "local xs: { number } = table.create(" + std::to_string(n) + ", 0)\n"
                "local ys: { number } = table.create(" + std::to_string(n) + ", 0)\n"
                "local zs: { number } = table.create(" + std::to_string(n) + ", 0)\n"
                "local cols: { number } = table.create(" + std::to_string(n) + ", 0)\n"
                "local c0 = theme.accent\n"
                "for i = 1, " + std::to_string(n) + " do\n"
                "    xs[i] = (i % 500) * 0.004 - 1.0\n"
                "    ys[i] = ((i // 500) % 500) * 0.004 - 1.0\n"
                "    zs[i] = 0.0\n"
                "    cols[i] = c0\n"
                "end\n"
                "function M.draw(ctx: UiContext)\n"
                "    if scene.begin('s', 600, 400, { camera = 'orbit' }) then\n"
                "        scene.points('pts', { xs = xs, ys = ys, zs = zs, colors = cols })\n"
                "        scene.finish()\n"
                "    end\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_scene_provider(&scene_provider);
            host.set_piece("bench_scene_pts", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        const double ms_100k = measure(100'000);
        BenchResult r = search_budget("scene_points", 65536, 1'048'576, kTargetMs, measure);
        char note[96];
        std::snprintf(note, sizeof note, "100k=%.2f ms", ms_100k);
        r.note = note;
        record(r);
    }

    // 14. scene_views (multiple scene.begin/finish viewports CPU overhead; GPU measured separately)
    {
        BenchSceneProvider scene_provider;
        auto measure = [&](std::size_t n) -> double {
            const std::string src =
                "local M = {}\n"
                "local xs = { 0, 1, -1 }\n"
                "local ys = { 0, 1, -1 }\n"
                "function M.draw(ctx: UiContext)\n"
                "    for i = 1, " + std::to_string(n) + " do\n"
                "        if scene.begin('s_' .. tostring(i), 120, 120) then\n"
                "            scene.points('p', { xs = xs, ys = ys })\n"
                "            scene.finish()\n"
                "        end\n"
                "    end\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_scene_provider(&scene_provider);
            host.set_piece("bench_scene_views", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        record(search_budget("scene_views_cpu", 8, 2048, kTargetMs, measure, "CPU-only; GPU capped separately"));
    }

    // 15. tensor_values (sources.tensor decode into Luau table)
    {
        auto measure = [&](std::size_t n) -> double {
            const std::string src =
                "local M = {}\n"
                "function M.draw(ctx: UiContext)\n"
                "    local t = sources.tensor('t')\n"
                "    if t then ui.text(tostring(#t.values)) end\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_tensor", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            caliper_ui::UiTensorData td;
            td.shape = {static_cast<std::int64_t>(n)};
            td.dtype = "f32";
            td.values.resize(n);
            for (std::size_t i = 0; i < n; ++i)
                td.values[i] = static_cast<double>(i & 255u) / 255.0;
            in.tensors["t"] = std::move(td);
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        const double ms_64k = measure(65536);
        BenchResult r = search_budget("tensor_values", 32768, 2'097'152, kTargetMs, measure);
        char note[96];
        std::snprintf(note, sizeof note, "65536=%.2f ms", ms_64k);
        r.note = note;
        record(r);
    }

    // 16. table_rows (sources.table decode 4-col rows into Luau tables)
    {
        auto measure = [&](std::size_t nrows) -> double {
            const std::string src =
                "local M = {}\n"
                "function M.draw(ctx: UiContext)\n"
                "    local tbl = sources.table('tbl')\n"
                "    if tbl then ui.text(tostring(#tbl.rows)) end\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_table", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            caliper_ui::UiTableData td;
            td.columns = {"id", "loss", "label", "ok"};
            td.total_rows = nrows;
            td.rows = nlohmann::json::array();
            td.rows.get_ref<nlohmann::json::array_t&>().reserve(nrows);
            for (std::size_t r = 0; r < nrows; ++r) {
                td.rows.push_back(nlohmann::json::array({static_cast<int>(r), 0.125 * static_cast<double>(r % 100), "row", (r & 1u) == 0}));
            }
            in.tables["tbl"] = std::move(td);
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        record(search_budget("table_rows", 2048, 1'048'576, kTargetMs, measure, "4-col rows"));
    }

    // 17. resource_elements (sources.resource decode 4-field structs into Luau tables)
    {
        auto measure = [&](std::size_t n) -> double {
            const std::string src =
                "local M = {}\n"
                "function M.draw(ctx: UiContext)\n"
                "    local r = sources.resource('res')\n"
                "    if r then ui.text(tostring(#r.values)) end\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_resource", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            caliper_ui::UiResourceData rd;
            rd.step = 1;
            rd.count = static_cast<std::uint32_t>(n);
            rd.stride = 16;
            rd.fields = {"x", "y", "z", "w"};
            rd.values = nlohmann::json::array();
            rd.values.get_ref<nlohmann::json::array_t&>().reserve(n);
            for (std::size_t i = 0; i < n; ++i) {
                rd.values.push_back(nlohmann::json{{"x", 1.0}, {"y", 2.0}, {"z", 3.0}, {"w", static_cast<double>(i)}});
            }
            in.resources["res"] = std::move(rd);
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        record(search_budget("resource_elements", 2048, 1'048'576, kTargetMs, measure, "4-field structs"));
    }

    // 18. commands_per_frame (cmd.run per frame)
    {
        auto measure = [&](std::size_t n) -> double {
            const std::string src =
                "local M = {}\n"
                "function M.draw(ctx: UiContext)\n"
                "    for i = 1, " + std::to_string(n) + " do\n"
                "        cmd.run('state.set', { id = 'k', value = i })\n"
                "    end\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_cmds", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        record(search_budget("commands_per_frame", 128, 1'048'576, kTargetMs, measure, "cmd.run calls"));
    }

    // 19. cmd_array_values (cmd.run with flat numeric Luau array)
    {
        auto measure = [&](std::size_t n) -> double {
            const std::string src =
                "local M = {}\n"
                "local vals: { number } = table.create(" + std::to_string(n) + ", 0.25)\n"
                "function M.draw(ctx: UiContext)\n"
                "    cmd.run('run.eval', { values = vals })\n"
                "end\n"
                "return M\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_cmd_arr", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            return run_panel_median_ms(ctx, host, in, look, 3);
        };
        record(search_budget("cmd_array_values", 16384, 2'097'152, kTargetMs, measure, "flat numeric array"));
    }

    }

    // New calls use the same full panel path and 100 ms search as the original guards.
    {
        auto measure = [&](std::size_t n) {
            const std::string src =
                "local keys: {string} = {}\n"
                "for i = 1, " + std::to_string(n) + " do keys[i] = tostring(i) end\n"
                "return { draw = function(ctx: UiContext)\n"
                "  for _, key in keys do anim.value(key, ctx.frame % 2, {duration = 1}) end\n"
                "end }\n";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_anim", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            return run_panel_median_ms(ctx, host, in, look);
        };
        record(search_budget("anim_channels", 8192, 1'048'576, kTargetMs, measure));
    }
    {
        auto measure = [&](std::size_t n) {
            const std::string src =
                "local function nest(n: number): ()\n"
                "  if n == 0 then ui.text('leaf') return end\n"
                "  ui.area(tostring(n), 0, 0, 1, 1, {padding = 0}, function() nest(n - 1) end)\n"
                "end\nreturn { draw = function(_ctx: UiContext) nest(" + std::to_string(n) + ") end }";
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_area", "h", src, lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            return run_panel_median_ms(ctx, host, in, look);
        };
        record(search_budget("area_depth", 8, 32, kTargetMs, measure, "layout callback ceiling: 32"));
    }
    {
        auto measure = [&](std::size_t n) {
            const std::string src =
                "local pts: {{number}} = {}\n"
                "for i = 1, " + std::to_string(n) + " do pts[i] = {i % 500, i % 317} end\n"
                "return { draw = function(_ctx: UiContext)\n"
                "  canvas.begin('c', 600, 400)\n"
                "  canvas.drag('d', 10, 10, {path = pts, radius = 5})\n"
                "  canvas.finish()\nend }";
            caliper_ui::UiPanelHost host;
            caliper_ui::UiFrameLimits path_lim = lim;
            path_lim.max_memory_bytes = 2u * 1024u * 1024u * 1024u;
            host.set_piece("bench_drag_path", "h", src, path_lim);
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            return run_panel_median_ms(ctx, host, in, look);
        };
        record(search_budget("gesture_path_points", 16384, 8'388'608, kTargetMs, measure,
                             "Luau path decode and host polyline projection"));
    }
    {
        auto measure = [&](std::size_t n) {
            std::vector<std::pair<float, float>> poly(n);
            for (std::size_t i = 0; i < n; ++i) {
                const double t = 6.283185307179586 * static_cast<double>(i) / static_cast<double>(n);
                poly[i] = {static_cast<float>(200 + 180 * std::cos(t)),
                           static_cast<float>(200 + 180 * std::sin(t))};
            }
            std::vector<double> samples;
            volatile std::size_t inside = 0;
            for (int frame = 0; frame < 4; ++frame) {
                const auto t0 = Clock::now();
                for (int mark = 0; mark < 1024; ++mark) {
                    inside += caliper_ui::gesture_point_in_polygon_even_odd(
                        static_cast<float>((mark % 32) * 12), static_cast<float>((mark / 32) * 12), poly);
                }
                if (frame > 0) samples.push_back(elapsed_ms(t0));
            }
            (void)inside;
            return median_of(samples);
        };
        record(search_budget("gesture_lasso_vertices", 256, 131072, kTargetMs, measure,
                             "1024 marks on a 32 by 32 grid; selection cost also scales with marks"));
    }
    {
        auto measure = [&](std::size_t n) {
            const int width = static_cast<int>(std::min<std::size_t>(8192, n));
            const int height = static_cast<int>((n + width - 1) / width);
            std::vector<float> values(static_cast<std::size_t>(width) * height, 0.5f);
            std::uint64_t serial = 0;
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            in.source_resolver = [&](std::string_view, caliper_ui::UiRawSource* out) {
                out->source_id = "map";
                out->serial = ++serial;
                out->shape = {height, width};
                out->dtype = caliper_ui::UiRawDType::f32;
                out->data = reinterpret_cast<const std::uint8_t*>(values.data());
                out->byte_len = values.size() * sizeof(float);
                return true;
            };
            caliper_ui::UiPanelHost host;
            host.set_piece("bench_source_texture", "h",
                "return {draw = function(_ctx: UiContext) "
                "ui.image('map', 'map', {width=800, height=600, min=0, max=1}) end}", lim);
            return run_panel_median_ms(ctx, host, in, look);
        };
        record(search_budget("source_texture_texels_cpu", 65536, 16'777'216, kTargetMs, measure,
                             "CPU fallback, fresh source serial each frame; no GPU transfer measurement"));
        record(BenchResult{"source_texture_side_cpu", 8192, measure(8192), true,
                           "8192 by 1 source texture; WebGPU dimension ceiling"});
    }
    {
        // The provider has no source renderer. This measures VM validation and dispatch only.
        BenchSceneProvider scene_provider;
        auto measure = [&](std::size_t n) {
            std::vector<float> values(n * 3, 0.5f);
            std::uint64_t serial = 0;
            caliper_ui::UiFrameInput in;
            in.panel_id = "p";
            in.source_resolver = [&](std::string_view, caliper_ui::UiRawSource* out) {
                out->source_id = "pts";
                out->serial = ++serial;
                out->shape = {static_cast<std::int64_t>(n), 3};
                out->dtype = caliper_ui::UiRawDType::f32;
                out->data = reinterpret_cast<const std::uint8_t*>(values.data());
                out->byte_len = values.size() * sizeof(float);
                return true;
            };
            caliper_ui::UiPanelHost host;
            host.set_scene_provider(&scene_provider);
            host.set_piece("bench_source_scene", "h",
                "return {draw = function(_ctx: UiContext) "
                "if scene.begin('s', 600, 400) then "
                "scene.points('p', {source='pts'}) scene.finish() end end}", lim);
            return run_panel_median_ms(ctx, host, in, look);
        };
        record(search_budget("source_scene_points_vm", 65536, 4'194'304, kTargetMs, measure,
                             "VM validation and dispatch only; no host conversion, GPU submission, or draw"));
    }

    std::printf("=== JSON ===\n{\n  \"platform\": \"%s\",\n  \"target_ms\": %.1f,\n  \"metrics\": {\n", platform, kTargetMs);
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::printf(
            "    \"%s\": {\"count\": %zu, \"ms\": %.2f, \"ceiling\": %s}%s\n",
            r.name.c_str(),
            r.count_100ms,
            r.ms_at_count,
            r.hit_ceiling ? "true" : "false",
            (i + 1 < results.size()) ? "," : "");
    }
    std::printf("  }\n}\n");
    return 0;
}
