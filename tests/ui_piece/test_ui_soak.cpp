#include "ui/sternbild_theme.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_limits.h"
#include "ui_piece/ui_vm.h"

#include <doctest/doctest.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct HeadlessImGui {
    ImGuiContext* imgui_ctx = nullptr;
    ImPlotContext* implot_ctx = nullptr;

    HeadlessImGui() {
        imgui_ctx = ImGui::CreateContext();
        ImGui::SetCurrentContext(imgui_ctx);
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(960.0f, 720.0f);
        io.DeltaTime = 1.0f / 60.0f;
        io.IniFilename = nullptr;
        io.Fonts->AddFontDefault();
        io.Fonts->Build();
        implot_ctx = ImPlot::CreateContext();
        ImPlot::SetCurrentContext(implot_ctx);
    }

    ~HeadlessImGui() {
        if (implot_ctx) ImPlot::DestroyContext(implot_ctx);
        if (imgui_ctx) ImGui::DestroyContext(imgui_ctx);
    }

    void new_frame() {
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(960.0f, 720.0f);
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
    }

    void end_frame() {
        ImGui::Render();
    }
};

struct ImGuiErrorCounter {
    ImGuiContext* ctx = nullptr;
    ImGuiErrorCallback prev_cb = nullptr;
    void* prev_ud = nullptr;
    bool prev_assert = true;
    int count = 0;
    std::string first_message;

    ImGuiErrorCounter() {
        ctx = ImGui::GetCurrentContext();
        if (ctx) {
            prev_cb = ctx->ErrorCallback;
            prev_ud = ctx->ErrorCallbackUserData;
            prev_assert = ctx->IO.ConfigErrorRecoveryEnableAssert;
            ctx->IO.ConfigErrorRecoveryEnableAssert = false;
            ctx->ErrorCallback = &on_error;
            ctx->ErrorCallbackUserData = this;
        }
    }

    ~ImGuiErrorCounter() {
        if (ctx) {
            ctx->ErrorCallback = prev_cb;
            ctx->ErrorCallbackUserData = prev_ud;
            ctx->IO.ConfigErrorRecoveryEnableAssert = prev_assert;
        }
    }

    static void on_error(ImGuiContext*, void* ud, const char* msg) {
        auto* self = static_cast<ImGuiErrorCounter*>(ud);
        if (!self) return;
        ++self->count;
        if (self->first_message.empty() && msg) self->first_message = msg;
    }
};

std::string read_file_text(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE_MESSAGE(f.is_open(), "Missing exemplar file: " << path.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

caliper_ui::UiTensorData make_synthetic_tensor(const std::vector<std::int64_t>& shape, double scale, double bias = 0.0) {
    caliper_ui::UiTensorData td;
    td.shape = shape;
    td.dtype = "f32";
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    td.values.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        td.values[i] = bias + scale * std::sin(static_cast<double>(i) * 0.13 + 0.4);
    }
    return td;
}

caliper_ui::UiTensorData make_probs_tensor(std::size_t batch, int peak_class) {
    caliper_ui::UiTensorData td;
    if (batch == 1) {
        td.shape = {10};
    } else {
        td.shape = {static_cast<std::int64_t>(batch), 10};
    }
    td.dtype = "f32";
    td.values.resize(batch * 10u);
    for (std::size_t b = 0; b < batch; ++b) {
        const int cls = (peak_class + static_cast<int>(b >= batch / 2 ? 5 : 0)) % 10;
        double sum = 0.0;
        for (int c = 0; c < 10; ++c) {
            const double v = (c == cls) ? 0.72 : (0.28 / 9.0);
            td.values[b * 10u + static_cast<std::size_t>(c)] = v;
            sum += v;
        }
        for (int c = 0; c < 10; ++c) td.values[b * 10u + static_cast<std::size_t>(c)] /= sum;
    }
    return td;
}

caliper_ui::UiTensorData make_logits_tensor(std::size_t batch, int peak_class) {
    caliper_ui::UiTensorData td;
    if (batch == 1) {
        td.shape = {10};
    } else {
        td.shape = {static_cast<std::int64_t>(batch), 10};
    }
    td.dtype = "f32";
    td.values.resize(batch * 10u);
    for (std::size_t b = 0; b < batch; ++b) {
        const int cls = (peak_class + static_cast<int>(b >= batch / 2 ? 5 : 0)) % 10;
        for (int c = 0; c < 10; ++c) {
            td.values[b * 10u + static_cast<std::size_t>(c)] =
                (c == cls) ? 4.2 : (-1.2 + 0.15 * static_cast<double>(c));
        }
    }
    return td;
}

caliper_ui::UiTensorData make_classification_tensor(const caliper_ui::UiTensorData& input,
                                                   const caliper_ui::UiTensorData& probabilities,
                                                   std::int64_t step) {
    // _watch_eval._classification_snapshot stores the step, 784 input values, and ten probabilities per row.
    const std::size_t batch = input.values.size() / 784u;
    caliper_ui::UiTensorData paired{{static_cast<std::int64_t>(batch), 795}, "f32", std::vector<double>(batch * 795)};
    for (std::size_t row = 0; row < batch; ++row) {
        paired.values[row * 795] = static_cast<double>(step);
        std::copy_n(input.values.begin() + row * 784, 784, paired.values.begin() + row * 795 + 1);
        std::copy_n(probabilities.values.begin() + row * 10, 10, paired.values.begin() + row * 795 + 785);
    }
    return paired;
}

caliper_ui::UiSeriesData make_series(std::size_t n, double start, double end) {
    caliper_ui::UiSeriesData s;
    s.x.resize(n);
    s.y.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double t = n > 1 ? static_cast<double>(i) / static_cast<double>(n - 1) : 1.0;
        s.x[i] = static_cast<double>((i + 1) * 10);
        s.y[i] = start + (end - start) * t;
    }
    return s;
}

caliper_ui::UiFrameInput make_exemplar_input(const std::string& name) {
    caliper_ui::UiFrameInput in;
    in.panel_id = "soak_" + name;
    in.width = 760.0f;
    in.height = 600.0f;
    in.dt = 1.0f / 60.0f;
    in.step = 100;
    in.viewer_only = false;

    in.cursor.step = 100;
    in.cursor.first = 10;
    in.cursor.latest = 100;
    in.cursor.live = true;
    in.cursor.has_history = true;
    for (int s = 10; s <= 100; s += 10) in.cursor.steps.push_back(s);

    // Common activation / draw tensors.
    if (name == "conv_layer_maps" || name == "dense_layer_response" || name == "pool_and_channel_detail") {
        in.tensors["eval_conv1"] = make_synthetic_tensor({32, 26, 26}, 1.2, 0.2);
        in.tensors["eval_conv2"] = make_synthetic_tensor({64, 24, 24}, 1.1, 0.15);
        in.tensors["eval_probs"] = make_probs_tensor(1, 4);
        in.states["act_mode"] = "relu";
        in.states["sort_mode"] = "index";
        in.states["colormap"] = "magma";
        in.states["selected_layer"] = "conv1";
        in.states["selected_channel"] = 3;
    }
    if (name == "dense_layer_response" || name == "pool_and_channel_detail") {
        in.tensors["eval_pool1"] = make_synthetic_tensor({64, 12, 12}, 1.0, 0.2);
    }
    if (name == "dense_layer_response") {
        in.tensors["eval_fc1"] = make_synthetic_tensor({128}, 1.5, 0.4);
        in.tensors["eval_fc1_pre"] = make_synthetic_tensor({128}, 2.0, 0.0);
        in.tensors["eval_fc2"] = make_logits_tensor(1, 4);
    }
    if (name == "pool_and_channel_detail") {
        in.tensors["conv1_filters"] = make_synthetic_tensor({32, 3, 3}, 0.5, 0.0);
    }
    if (name == "digit_draw_pad") {
        in.tensors["eval_input"] = make_synthetic_tensor({1, 1, 28, 28}, 0.8, 0.1);
        in.tensors["eval_probs"] = make_probs_tensor(1, 7);
        in.states["stamp_digit"] = -1;
    }
    if (name == "mnist_class_axes" || name == "mnist_digit_inspector") {
        caliper_ui::UiTensorData labels;
        labels.shape = {512};
        labels.dtype = "f32";
        labels.values.resize(512);
        for (std::size_t i = 0; i < 512; ++i) labels.values[i] = static_cast<double>(i % 10);
        in.tensors["labels"] = std::move(labels);

        caliper_ui::UiTensorData logits;
        logits.shape = {512, 10};
        logits.dtype = "f32";
        logits.values.resize(512u * 10u);
        for (std::size_t i = 0; i < 512; ++i) {
            const int true_c = static_cast<int>(i % 10);
            const int pred_c = (i % 17 == 0) ? ((true_c + 1) % 10) : true_c;
            for (int c = 0; c < 10; ++c) {
                logits.values[i * 10u + static_cast<std::size_t>(c)] =
                    (c == pred_c) ? 5.0 : (-1.0 + 0.1 * static_cast<double>(c));
            }
        }
        in.tensors["logits"] = std::move(logits);
        in.tensors["trajectory"] = make_logits_tensor(16, 4);
        in.states["selected_digit"] = 4;
        in.states["projection_space"] = "probs";
    }
    if (name == "mnist_digit_inspector") {
        in.tensors["image_top"] = make_synthetic_tensor({14, 28}, 0.45, 0.5);
        in.tensors["image_bot"] = make_synthetic_tensor({14, 28}, 0.45, 0.5);
        in.series["accuracy"] = make_series(40, 0.35, 0.96);
        in.series["loss"] = make_series(40, 1.80, 0.12);
    }
    if (name == "digit_occlusion" || name == "spatial_robustness" || name == "mnist_probe_scores") {
        for (int page = 0; page < 8; ++page)
            in.tensors["images_" + std::to_string(page)] = make_synthetic_tensor({64, 784}, 0.4, 0.5);
        in.tensors["labels"] = {{512}, "f32", std::vector<double>(512, 4)};
        // Digit Occlusion reads the last loss at the step before the checkpoint.
        in.series["loss"] = {{99.0}, {0.12}};
        in.tensors["eval_result"] = make_classification_tensor(
            make_synthetic_tensor({1, 1, 28, 28}, 0.45, 0.5), make_probs_tensor(1, 4), 100);
        in.states["probe_method"] = "occlusion";
        // The scan reads the scores reply of the run, which exists before the first reply as an empty view.
        in.tensors["eval_reply"] = {{1, 12}, "f32", std::vector<double>(12, 0.0)};
    }
    if (name == "mnist_probe_scores") {
        const auto probabilities = make_probs_tensor(1, 4);
        for (int c = 0; c < 10; ++c) in.states["sr_score_" + std::to_string(c)] = probabilities.values[c];
        in.states["sr_digit"] = 0;
    }
    if (name == "spatial_robustness") {
        in.tensors["draws"] = {{512, 51}, "f32", std::vector<double>(512 * 51, std::nan(""))};
    }
    return in;
}

void service_synthetic_eval(const caliper_ui::UiPanelDrawOutput& out, caliper_ui::UiFrameInput& in) {
    for (const auto& sw : out.state_writes) {
        in.states[sw.id] = sw.value;
    }
    for (const auto& cmd : out.commands) {
        if (cmd.name != "run.eval") continue;
        caliper_ui::UiTensorData ev_in;
        if (const auto found = cmd.buffers.find("values"); found != cmd.buffers.end()) {
            const auto& bytes = *found->second;
            ev_in.values.resize(bytes.size() / sizeof(float));
            for (std::size_t i = 0; i < ev_in.values.size(); ++i) {
                float value;
                std::memcpy(&value, bytes.data() + i * sizeof(float), sizeof(float));
                ev_in.values[i] = value;
            }
        } else if (cmd.args.contains("values") && cmd.args["values"].is_array()) {
            for (const auto& value : cmd.args["values"]) ev_in.values.push_back(value.get<double>());
        }
        const std::size_t batch = ev_in.values.size() / 784u;
        if (batch == 0) continue;
        if (cmd.args.value("reply", std::string("full")) == "scores") {
            // A scores reply: the tag, the step, then 10 log-probabilities for each row.
            caliper_ui::UiTensorData reply;
            std::size_t rows = batch;
            if (cmd.args.contains("expand")) {
                const auto& affine = cmd.args.at("expand").at("affine");
                rows = batch * (1 + affine.at("dx").size() * affine.at("dy").size() * affine.at("angles").size());
            }
            reply.shape = {static_cast<std::int64_t>(rows), 12};
            reply.dtype = "f32";
            reply.values.assign(rows * 12, 0.0);
            for (std::size_t r = 0; r < rows; ++r) {
                reply.values[r * 12] = cmd.args.at("tag").get<double>();
                reply.values[r * 12 + 1] = static_cast<double>(in.step.value_or(-1));
                for (std::size_t c = 0; c < 10; ++c) reply.values[r * 12 + 2 + c] = std::log(c == 4 ? 0.8 : 0.2 / 9.0);
            }
            const std::string key = cmd.args.value("key", std::string());
            const std::string destination = key == "grid" ? "grid_reply" : "eval_reply";
            reply.generation = in.tensors[destination].generation + 1;
            in.tensors[destination] = std::move(reply);
            continue;
        }
        ev_in.shape = {static_cast<std::int64_t>(batch), 1, 28, 28};
        ev_in.dtype = "f32";
        auto probabilities = make_probs_tensor(batch, 4);
        auto paired = make_classification_tensor(ev_in, probabilities, in.step.value_or(-1));
        paired.generation = in.tensors["eval_result"].generation + 1;
        in.tensors["eval_result"] = std::move(paired);
        in.tensors["eval_input"] = std::move(ev_in);
        in.tensors["eval_probs"] = std::move(probabilities);
        in.tensors["eval_output"] = make_logits_tensor(batch, 4);
        in.tensors["eval_fc1"] = make_synthetic_tensor({static_cast<std::int64_t>(batch), 128}, 1.0, 0.3);
    }
}

}  // namespace

TEST_CASE("ui_piece soak: 2,000 frames on every MNIST exemplar shows zero refusals and flat post-GC heap" * doctest::test_suite("nightly")) {
    const std::filesystem::path root(CALIPER_TEST_SOURCE_ROOT);
    const std::vector<std::string> exemplars = {
        "conv_layer_maps",
        "dense_layer_response",
        "digit_draw_pad",
        "mnist_class_axes",
        "mnist_digit_inspector",
        "pool_and_channel_detail",
        "digit_occlusion",
        "mnist_probe_scores",
        "spatial_robustness",
    };

    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    constexpr int kWarmupFrames = 20;
    constexpr int kSoakFrames = 2000;

    std::printf("\n[soak] %-26s %9s %9s %9s %9s %9s %9s %10s %7s\n",
                "exemplar", "warmup_B", "f500_B", "f1000_B", "f1500_B", "f2000_B", "range_B", "peak_B", "avg_ms");

    for (const std::string& name : exemplars) {
        CAPTURE(name);
        const bool probe = name == "digit_occlusion";
        const std::string piece = probe ? "mnist_transform_probe" : name;
        const char* version = probe || piece == "digit_draw_pad" ? "4"
            : (piece == "conv_layer_maps" || piece == "pool_and_channel_detail" || piece == "dense_layer_response" || piece == "mnist_probe_scores") ? "2" : "1";
        const std::filesystem::path path = root / "examples" / "mnist" / "pieces" / piece / version / "ui.luau";
        const std::string src = read_file_text(path);

        caliper_ui::UiPanelHost host;
        host.set_piece("soak_" + name, "sha256:soak_" + name, src);
        REQUIRE_MESSAGE(host.diagnostic().ok(),
                        name << ": " << host.diagnostic().code << ": " << host.diagnostic().message);

        caliper_ui::UiFrameInput in = make_exemplar_input(name);

        // Probe scans must finish before heap growth becomes a leak measurement.
        const int expected = 23 * 23;
        int warmup_frames = 0;
        for (int f = 1; f <= kSoakFrames; ++f) {
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(800.0f, 640.0f));
            ImGui::Begin(("Soak " + name).c_str());
            in.frame = static_cast<std::uint64_t>(f);
            const auto out = host.draw(ImVec2(8.0f, 8.0f), ImVec2(768.0f, 608.0f), in, look);
            ImGui::End();
            ui.end_frame();
            REQUIRE_MESSAGE(out.error.ok(),
                            name << " warmup frame " << f << ": " << out.error.code << ": " << out.error.message);
            REQUIRE_FALSE(out.error_card);
            REQUIRE_MESSAGE(!out.empty_state, out.source_gate.missing);
            service_synthetic_eval(out, in);
            warmup_frames = f;
            if (f >= kWarmupFrames && (!probe || in.states.at("completed") == expected)) break;
        }
        if (probe) REQUIRE(in.states.at("completed") == expected);
        if (name == "mnist_probe_scores") REQUIRE(in.states.at("sr_scan_digits") == 512);
        if (name == "spatial_robustness") REQUIRE(in.states.at("sr_land_done") == 13);

        const std::size_t warmup_heap = host.collect_garbage();
        std::size_t heap_500 = 0;
        std::size_t heap_1000 = 0;
        std::size_t heap_1500 = 0;
        double total_ms = 0.0;

        // 2,000-frame soak.
        for (int f = 1; f <= kSoakFrames; ++f) {
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(800.0f, 640.0f));
            ImGui::Begin(("Soak " + name).c_str());
            in.frame = static_cast<std::uint64_t>(warmup_frames + f);
            const auto out = host.draw(ImVec2(8.0f, 8.0f), ImVec2(768.0f, 608.0f), in, look);
            ImGui::End();
            ui.end_frame();
            if (!out.error.ok() || out.error_card) {
                FAIL_CHECK(name << " soak frame " << f << ": " << out.error.code << ": " << out.error.message);
                break;
            }
            total_ms += out.frame_ms;
            service_synthetic_eval(out, in);
            if (f == 500) heap_500 = host.collect_garbage();
            if (f == 1000) heap_1000 = host.collect_garbage();
            if (f == 1500) heap_1500 = host.collect_garbage();
        }

        const std::size_t final_heap = host.collect_garbage();
        const std::size_t peak_heap = host.peak_memory_bytes();
        // A cache can shrink after warmup. Check its steady span separately from net growth.
        const std::size_t samples[4] = {heap_500, heap_1000, heap_1500, final_heap};
        std::size_t min_heap = samples[0];
        std::size_t max_heap = samples[0];
        for (std::size_t s : samples) {
            if (s < min_heap) min_heap = s;
            if (s > max_heap) max_heap = s;
        }
        const std::size_t heap_range = max_heap - min_heap;
        const std::int64_t growth =
            static_cast<std::int64_t>(final_heap) - static_cast<std::int64_t>(warmup_heap);
        const std::int64_t steady_growth =
            static_cast<std::int64_t>(final_heap) - static_cast<std::int64_t>(heap_500);
        const double avg_ms = total_ms / static_cast<double>(kSoakFrames);

        std::printf("[soak] %-26s %9zu %9zu %9zu %9zu %9zu %9zu %10zu %7.3f\n",
                    name.c_str(),
                    warmup_heap,
                    heap_500,
                    heap_1000,
                    heap_1500,
                    final_heap,
                    heap_range,
                    peak_heap,
                    avg_ms);
        std::fflush(stdout);

        // pool_and_channel_detail spans 1,360 B over 20,000 post-GC samples on arm64.
        // Heap snapshots keep the same objects: only Luau's coroutine stack changes
        // size as draws expand it and full collection shrinks it. The span does
        // not grow with frame count. Allow 2 KiB for that bounded stack
        // capacity, without counting free slots in Luau allocator pages.
        constexpr std::size_t kLiveHeapDriftBytes = 2u * 1024u;
        CHECK_MESSAGE(heap_range <= kLiveHeapDriftBytes,
                      name << " post-GC heap span " << heap_range << " B exceeded the 2 KiB live-heap allowance");
        CHECK_MESSAGE(steady_growth <= static_cast<std::int64_t>(kLiveHeapDriftBytes),
                      name << " steady post-GC heap (500->2000) grew by " << steady_growth << " bytes");
        CHECK_MESSAGE(growth <= static_cast<std::int64_t>(kLiveHeapDriftBytes),
                      name << " post-GC heap grew by " << growth << " bytes over " << kSoakFrames << " frames");
        CHECK(peak_heap < caliper_ui::limits::kMemoryBytesMax);
    }

    CHECK_MESSAGE(errors.count == 0, errors.first_message);
}
