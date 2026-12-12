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
    std::string text = ss.str();
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    return text;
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
    if (name == "digit_draw_pad" || name == "stroke_evidence") {
        in.tensors["eval_input"] = make_synthetic_tensor({1, 1, 28, 28}, 0.8, 0.1);
        in.tensors["eval_probs"] = make_probs_tensor(1, 7);
        in.tensors["eval_result"] =
            make_classification_tensor(in.tensors.at("eval_input"), in.tensors.at("eval_probs"), 100);
        in.states["stamp_digit"] = -1;
        in.can_evaluate = false;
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
    if (name == "morph_digit_selector" || name == "morph_boundary_stage") {
        in.tensors["bank"] = make_synthetic_tensor({280, 224}, 0.45, 0.5);
        caliper_ui::UiTensorData meta;
        meta.shape = {80, 4};
        meta.dtype = "f32";
        meta.values.resize(320);
        for (int slot = 0; slot < 80; ++slot) {
            const int cls = slot / 8;
            meta.values[static_cast<std::size_t>(slot) * 4u + 0u] = static_cast<double>(cls);
            meta.values[static_cast<std::size_t>(slot) * 4u + 1u] = static_cast<double>(cls);
            meta.values[static_cast<std::size_t>(slot) * 4u + 2u] = 0.94;
            meta.values[static_cast<std::size_t>(slot) * 4u + 3u] = static_cast<double>(slot * 3);
        }
        in.tensors["meta"] = std::move(meta);
        in.states["digit_a"] = 32;
        in.states["digit_b"] = 72;
        in.states["morph_mode"] = "linear";
        in.states["morph_alpha"] = 0.48;
        in.states["rescan_seq"] = 0;
        in.states["flip_alpha"] = 0.50;
        in.states["flip_from"] = 4;
        in.states["flip_to"] = 9;
        in.states["flip_prob"] = 0.51;
        in.states["flip_slope"] = 3.2;
        in.states["flip_count"] = 1;
        in.series["acc"] = make_series(40, 0.35, 0.96);
        in.series["loss"] = make_series(40, 1.80, 0.12);
    }
    if (name == "morph_boundary_stage") {
        in.tensors["eval_probs"] = make_probs_tensor(1, 4);
        in.tensors["eval_output"] = make_logits_tensor(1, 4);
        in.tensors["eval_input"] = make_synthetic_tensor({1, 1, 28, 28}, 0.45, 0.5);
        in.tensors["eval_fc1"] = make_synthetic_tensor({1, 128}, 1.0, 0.3);
        in.tensors["eval_result"] = make_classification_tensor(in.tensors.at("eval_input"), in.tensors.at("eval_probs"), 100);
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
    if (name == "stroke_evidence") {
        constexpr std::int64_t rows = 1 + 23 * 23;
        caliper_ui::UiTensorData scores{{rows, 12}, "f32", std::vector<double>(rows * 12)};
        for (std::int64_t row = 0; row < rows; ++row) {
            scores.values[row * 12] = 1;
            scores.values[row * 12 + 1] = 100;
            const double p = 0.9 - 0.4 * row / rows;
            for (int digit = 0; digit < 10; ++digit)
                scores.values[row * 12 + 2 + digit] = std::log(digit == 7 ? p : (1.0 - p) / 9.0);
        }
        in.tensors["eval_reply"] = std::move(scores);
    }
    if (name == "digit_draw_pad" || name == "stroke_evidence" || name == "conv_layer_maps" ||
        name == "dense_layer_response" || name == "pool_and_channel_detail") {
        const std::string full_id(32, 'a');
        const std::string scores_id(32, 'b');
        in.states["draw_evaluation"] = full_id;
        for (const auto& [slot, value] : in.tensors) {
            if (slot.rfind("eval_", 0) != 0) continue;
            const bool scores = slot == "eval_reply";
            in.bound_sources.push_back({slot, slot, caliper::SourceState::ready, 100, true, false,
                                        scores ? scores_id : full_id, scores ? full_id : std::string()});
        }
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
        if (cmd.args.contains("expand") && cmd.args.at("expand").contains("occlude")) {
            const int size = cmd.args.at("expand").at("occlude").at("size").get<int>();
            const int side = 29 - size;
            const int rows = 1 + side * side;
            caliper_ui::UiTensorData reply{{rows, 12}, "f32", std::vector<double>(rows * 12, 0.0)};
            for (int r = 0; r < rows; ++r) {
                reply.values[r * 12] = cmd.args.value("tag", 0);
                reply.values[r * 12 + 1] = static_cast<double>(in.step.value_or(-1));
                for (int c = 0; c < 10; ++c)
                    reply.values[r * 12 + 2 + c] = std::log(c == 4 ? 0.8 : 0.2 / 9.0);
            }
            reply.generation = in.tensors["eval_reply"].generation + 1;
            in.tensors["eval_reply"] = std::move(reply);
            for (const auto* slot : {"eval_result", "eval_reply"}) {
                auto it = std::find_if(in.bound_sources.begin(), in.bound_sources.end(),
                                       [&](const auto& source) { return source.slot == slot; });
                if (it != in.bound_sources.end()) {
                    it->evaluation_id = cmd.evaluation_id;
                    it->parent_evaluation.clear();
                }
            }
        }
    }
}

}  // namespace

TEST_CASE("Morph bars use only the matching endpoint label") {
    HeadlessImGui ui;
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) /
        "examples/mnist/pieces/morph_boundary_stage/4/ui.luau";
    std::string source = read_file_text(path);
    const auto call = source.find("class_bars.draw(0, 0, cw, bars_h,");
    REQUIRE(call != std::string::npos);
    source.replace(call, std::string("class_bars.draw").size(), "observe_bars");
    source.insert(source.find("\n") + 1, R"(
local function observe_bars(x: number, y: number, w: number, h: number, values: any, opts: any): ()
    state.set("observed_label", opts.true_class or -1)
    class_bars.draw(x, y, w, h, values, opts)
end
)");
    for (double alpha : {0.0, 0.48, 1.0}) {
        caliper_ui::UiPanelHost host;
        host.set_piece("morph", "morph", source);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
        auto in = make_exemplar_input("morph_boundary_stage");
        in.states["digit_a"] = 32;
        in.states["digit_b"] = 72;
        in.states["morph_alpha"] = alpha;
        // The bars are model output, so they appear with the first score. The synthetic service answers each request.
        for (int frame = 0; frame < 8 && !in.states.contains("observed_label"); ++frame) {
            ui.new_frame();
            ImGui::SetNextWindowSize(ImVec2(800, 640));
            ImGui::Begin("Morph Labels");
            const auto out = host.draw(ImVec2(8, 8), ImVec2(768, 608), in, caliper_ui::sternbild_ui_look());
            ImGui::End();
            ui.end_frame();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            service_synthetic_eval(out, in);
            // Counterpart: before the first reply there are no bars at all.
            if (frame == 0) CHECK_FALSE(in.states.contains("observed_label"));
        }
        CHECK(in.states["observed_label"] == (alpha == 0 ? 4 : alpha == 1 ? 9 : -1));
    }
}

TEST_CASE("Morph sweep completes when the input view retains one image") {
    HeadlessImGui ui;
    caliper_ui::UiPanelHost host;
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) /
        "examples/mnist/pieces/morph_boundary_stage/4/ui.luau";
    host.set_piece("morph", "morph", read_file_text(path));
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    auto in = make_exemplar_input("morph_boundary_stage");
    int requests = 0;
    for (int frame = 0; frame < 200; ++frame) {
        ui.new_frame();
        ImGui::SetNextWindowSize(ImVec2(800, 640));
        ImGui::Begin("Morph Sweep");
        in.frame++;
        const auto out = host.draw(ImVec2(8, 8), ImVec2(768, 608), in, caliper_ui::sternbild_ui_look());
        ImGui::End();
        ui.end_frame();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        service_synthetic_eval(out, in);
        requests += static_cast<int>(out.commands.size());
        // Draw can leave this view at one image while Morph evaluates a batch.
        auto& input = in.tensors["eval_input"];
        input.shape = {28, 28};
        input.values.resize(784);
        if (requests >= 2 && in.states.value("flip_alpha", -1.0) >= -0.25 &&
            in.tensors["eval_probs"].values.size() == 10) break;
    }
    CHECK(requests >= 2);
    CHECK(in.states.value("flip_alpha", -1.0) >= -0.25);
    CHECK(in.tensors["eval_probs"].values.size() == 10);
}

TEST_CASE("Morph rail cancellation restores alpha before the press") {
    HeadlessImGui ui;
    ImGui::GetIO().ConfigInputTrickleEventQueue = false;
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) /
        "examples/mnist/pieces/morph_boundary_stage/4/ui.luau";
    std::string source = read_file_text(path);
    const auto point = source.find("local lp = canvas.local_pointer()");
    REQUIRE(point != std::string::npos);
    source.insert(point, R"(
        local tx, ty = canvas.to_screen(rail_x0 + rail_w * 0.8, rail_y + rail_h / 2)
        state.set("rail_test_x", tx)
        state.set("rail_test_y", ty)
        )");
    caliper_ui::UiPanelHost host;
    host.set_piece("morph", "morph", source);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    auto in = make_exemplar_input("morph_boundary_stage");
    auto frame = [&] {
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(800, 640));
        ImGui::Begin("Morph Cancellation");
        in.frame++;
        const auto out = host.draw(ImVec2(8, 8), ImVec2(768, 608), in, caliper_ui::sternbild_ui_look());
        ImGui::End();
        ui.end_frame();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        for (const auto& sw : out.state_writes) in.states[sw.id] = sw.value;
        REQUIRE_MESSAGE(!out.empty_state, out.source_gate.missing);
    };
    frame();
    auto& io = ImGui::GetIO();
    io.AddMousePosEvent(in.states["rail_test_x"].get<float>(), in.states["rail_test_y"].get<float>());
    frame();
    io.AddMouseButtonEvent(0, true);
    frame();
    CHECK(in.states["morph_alpha"].get<double>() == doctest::Approx(0.8).epsilon(0.002));
    io.AddKeyEvent(ImGuiKey_Escape, true);
    frame();
    CHECK(in.states["morph_alpha"].get<double>() == doctest::Approx(0.48));
}

namespace {

// The v3 Morph stage with test probes: it counts the bar draws, names the bar classes, and publishes the alpha of the
// last scored image, the model step of the shown curve and the number of samples of the shown curve.
std::string probed_morph_source(bool probe_recompute = false) {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) /
        "examples/mnist/pieces/morph_boundary_stage/4/ui.luau";
    std::string source = read_file_text(path);
    auto replace_once = [&](const std::string& from, const std::string& to) {
        const auto at = source.find(from);
        REQUIRE_MESSAGE(at != std::string::npos, from);
        source.replace(at, from.size(), to);
    };
    replace_once("class_bars.draw(0, 0, cw, bars_h,", "observe_bars(0, 0, cw, bars_h,");
    replace_once("ui.progress_bar(rows / SCAN_ROWS_MAX,", "observe_progress(rows / SCAN_ROWS_MAX,");
    replace_once("    scored_step = result.values[1]\n",
                 "    scored_step = result.values[1]\n    state.set(\"test_scored_alpha\", alpha)\n");
    replace_once("    curve_step = result.values[1]\n    curve_version += 1\n",
                 "    curve_step = result.values[1]\n    curve_version += 1\n"
                 "    state.set(\"test_samples\", #samples)\n    state.set(\"test_curve_step\", curve_step)\n");
    if (probe_recompute) {
        const std::pair<std::string, std::string> probes[] = {
            {"    local a = math.clamp(alpha, 0.0, 1.0)\n", "test_blend_computed"},
            {"    local budget = ROWS_PER_FRAME\n", "test_sweep_prepared"},
            {"    local last = math.min(filmstrip_next + FILM_PER_FRAME - 1, FILM_COUNT)\n", "test_filmstrip_rebuilt"},
            {"    local n = #samples\n    local built: PlotCache = {", "test_plot_rebuilt"},
        };
        for (const auto& [site, state] : probes) {
            replace_once(site, "    state.set(\"" + state + "\", true)\n" + site);
        }
    }
    source.insert(source.find("\n") + 1, R"(
local bars_count = 0
local function observe_bars(x: number, y: number, w: number, h: number, values: any, opts: any): ()
    bars_count += 1
    state.set("bars_drawn", bars_count)
    state.set("bars_pred", opts.pred_class or -1)
    class_bars.draw(x, y, w, h, values, opts)
end
local progress_count = 0
local function observe_progress(fraction: number, label: string): ()
    progress_count += 1
    state.set("progress_drawn", progress_count)
    state.set("progress_fraction", fraction)
    state.set("progress_label", label)
    ui.progress_bar(fraction, label)
end
)");
    return source;
}

struct MorphRun {
    HeadlessImGui ui;
    caliper_ui::UiPanelHost host;
    caliper_ui::UiFrameInput in = make_exemplar_input("morph_boundary_stage");
    caliper_ui::UiPanelDrawOutput out;
    std::vector<caliper_ui::UiCommandCall> sent;

    explicit MorphRun(std::string source = probed_morph_source()) {
        host.set_piece("morph", "morph", source);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    }

    // One frame. The state writes of the panel reach the next frame, as the host does.
    const caliper_ui::UiPanelDrawOutput& frame() {
        ui.new_frame();
        ImGui::SetNextWindowSize(ImVec2(800, 640));
        ImGui::Begin("Morph Probe");
        in.frame++;
        out = host.draw(ImVec2(8, 8), ImVec2(768, 608), in, caliper_ui::sternbild_ui_look());
        ImGui::End();
        ui.end_frame();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        for (const auto& write : out.state_writes) in.states[write.id] = write.value;
        sent = out.commands;
        return out;
    }

    static std::vector<double> sent_values(const caliper_ui::UiCommandCall& command) {
        std::vector<double> values;
        if (const auto found = command.buffers.find("values"); found != command.buffers.end()) {
            const auto& bytes = *found->second;
            values.resize(bytes.size() / sizeof(float));
            for (std::size_t i = 0; i < values.size(); ++i) {
                float value;
                std::memcpy(&value, bytes.data() + i * sizeof(float), sizeof(float));
                values[i] = value;
            }
        } else {
            for (const auto& value : command.args["values"]) values.push_back(value.get<double>());
        }
        return values;
    }

    // The reply of one request. `flip_at` rows from it are class 9 and the rest class 4, or no flip when it is negative.
    void reply(const std::vector<double>& input, std::int64_t step, int flip_at) {
        const std::size_t batch = input.size() / 784u;
        caliper_ui::UiTensorData ev_in;
        ev_in.shape = {static_cast<std::int64_t>(batch), 1, 28, 28};
        ev_in.dtype = "f32";
        ev_in.values = input;
        caliper_ui::UiTensorData probs;
        probs.shape = {static_cast<std::int64_t>(batch), 10};
        probs.dtype = "f32";
        probs.values.assign(batch * 10u, 0.02);
        caliper_ui::UiTensorData logits = probs;
        for (std::size_t b = 0; b < batch; ++b) {
            const std::size_t cls = (flip_at >= 0 && static_cast<int>(b) >= flip_at) ? 9u : 4u;
            probs.values[b * 10u + cls] = 0.82;
            logits.values[b * 10u + cls] = 4.0;
        }
        auto paired = make_classification_tensor(ev_in, probs, step);
        paired.generation = in.tensors["eval_result"].generation + 1;
        in.tensors["eval_result"] = std::move(paired);
        in.tensors["eval_input"] = std::move(ev_in);
        in.tensors["eval_probs"] = std::move(probs);
        in.tensors["eval_output"] = std::move(logits);
        in.tensors["eval_fc1"] = make_synthetic_tensor({static_cast<std::int64_t>(batch), 128}, 1.0, 0.3);
    }

    std::size_t sent_rows() const {
        return sent.empty() ? 0u : sent_values(sent[0]).size() / 784u;
    }

    // Draws and answers every request until the scan is complete and the live image is scored.
    void settle(std::int64_t step) {
        for (int i = 0; i < 80; ++i) {
            frame();
            if (!sent.empty()) {
                reply(sent_values(sent[0]), step, static_cast<int>(sent_rows() / 2));
                continue;
            }
            if (i > 6 && in.states.value("test_scored_alpha", -1.0) >= 0 && in.states.value("test_samples", 0) >= 20) {
                frame();
                if (sent.empty()) return;
                reply(sent_values(sent[0]), step, static_cast<int>(sent_rows() / 2));
            }
        }
    }
};

}  // namespace

TEST_CASE("Morph scan asks for the whole curve each time and draws only the newest reply") {
    MorphRun run;
    std::vector<std::size_t> rows;
    bool have = false;
    for (int i = 0; i < 80 && rows.size() < 3; ++i) {
        if (!have) run.frame();
        have = false;
        if (run.sent.empty()) continue;
        rows.push_back(run.sent_rows());
        // Each reply is a curve at its own model step.
        const std::int64_t step = 100 + static_cast<std::int64_t>(rows.size());
        run.reply(MorphRun::sent_values(run.sent[0]), step, static_cast<int>(rows.back() / 2));
        // The frame that shows the reply sends the next request.
        run.frame();
        CHECK(run.in.states.value("test_curve_step", -1) == step);
        CHECK(run.in.states.value("test_samples", 0) == static_cast<int>(rows.back()) - 1);
        have = !run.sent.empty();
    }
    REQUIRE(rows.size() == 3);
    CHECK(rows[0] == 16);
    CHECK(rows[1] == 28);
    CHECK(rows[2] == 39);
}

TEST_CASE("Morph rescan waits for a new reply generation") {
    MorphRun run;
    run.frame();
    run.frame();
    REQUIRE(run.sent_rows() == 16);
    const auto old_request = MorphRun::sent_values(run.sent[0]);
    run.reply(old_request, 100, 8);
    run.frame();
    CHECK(run.in.states.value("test_samples", 0) == 15);
    REQUIRE(run.sent_rows() == 28);
    const auto refinement = MorphRun::sent_values(run.sent[0]);
    const auto old_reply = run.in.tensors.at("eval_result");
    run.in.states["rescan_seq"] = 1;
    run.frame();
    run.frame();
    CHECK(run.sent.empty());
    CHECK(run.in.states.value("progress_label", std::string()) == "Scanning 16 of 39");
    run.reply(refinement, 100, 8);
    run.frame();
    REQUIRE(run.sent_rows() == 16);
    const auto new_request = MorphRun::sent_values(run.sent[0]);
    const auto latest_reply = run.in.tensors.at("eval_result");
    run.in.tensors["eval_result"] = old_reply;
    for (int i = 0; i < 4; ++i) {
        run.frame();
        CHECK(run.sent.empty());
        CHECK(run.in.states.value("flip_count", -1) == 0);
    }
    run.in.tensors["eval_result"] = latest_reply;
    run.reply(new_request, 100, 8);
    run.frame();
    CHECK(run.in.states.value("flip_count", 0) > 0);
    CHECK(run.sent_rows() == 28);
}

TEST_CASE("Morph rescan retires a late reply that matches the fresh scan") {
    for (const std::int64_t step : {100, 101}) {
        MorphRun run;
        run.frame();
        run.frame();
        REQUIRE(run.sent_rows() == 16);
        const auto old_request = MorphRun::sent_values(run.sent[0]);
        run.in.states["rescan_seq"] = 1;
        run.frame();
        run.frame();
        CHECK(run.sent.empty());
        CHECK(run.in.states.value("flip_count", -1) == 0);

        run.in.step = step;
        run.in.cursor.step = step;
        run.in.cursor.latest = step;
        run.reply(old_request, step, 8);
        run.frame();
        CHECK(run.in.states.value("test_samples", 0) == 0);
        CHECK(run.in.states.value("bars_drawn", 0) == 0);
        REQUIRE(run.sent_rows() == 16);
        const auto fresh_request = MorphRun::sent_values(run.sent[0]);
        CHECK(fresh_request == old_request);

        run.frame();
        CHECK(run.sent.empty());
        CHECK(run.in.states.value("flip_count", -1) == 0);
        run.reply(fresh_request, step, 8);
        run.frame();
        CHECK(run.in.states.value("test_samples", 0) == 15);
        CHECK(run.in.states.value("test_curve_step", -1) == step);
        CHECK(run.in.states.value("bars_drawn", 0) > 0);
        CHECK(run.sent_rows() == 28);
    }
}

TEST_CASE("Morph waits for a single-row reply before it replaces an unanswered sweep") {
    for (const bool old_reply_arrives : {false, true}) {
        MorphRun run;
        run.frame();
        run.frame();
        REQUIRE(run.sent_rows() == 16);
        const auto old_request = MorphRun::sent_values(run.sent[0]);
        run.in.states["rescan_seq"] = 1;
        run.frame();
        for (int i = 0; i < 90; ++i) {
            run.frame();
            REQUIRE(run.sent.empty());
        }
        run.frame();
        CHECK(run.sent.empty());
        run.frame();
        REQUIRE(run.sent_rows() == 1);
        CHECK(run.in.states.value("progress_label", std::string()) == "Scanning 16 of 39");
        const auto drain = MorphRun::sent_values(run.sent[0]);
        REQUIRE(std::equal(drain.begin(), drain.end(), old_request.begin()));

        if (old_reply_arrives) {
            run.reply(old_request, 100, 8);
            run.frame();
            CHECK(run.sent.empty());
            CHECK(run.in.states.value("bars_drawn", 0) == 0);
        }
        run.reply(drain, 100, -1);
        run.frame();
        CHECK(run.in.states.value("bars_drawn", 0) == 0);
        CHECK(run.in.states.value("flip_count", -1) == 0);
        REQUIRE(run.sent_rows() == 16);
        const auto fresh_request = MorphRun::sent_values(run.sent[0]);
        CHECK(fresh_request == old_request);
        run.reply(fresh_request, 100, 8);
        run.frame();
        CHECK(run.in.states.value("bars_drawn", 0) > 0);
        CHECK(run.sent_rows() == 28);
    }
}

TEST_CASE("Morph sends a recovery request when the first reply source is absent") {
    for (const bool rescan : {false, true}) {
        MorphRun run;
        run.in.tensors.erase("eval_result");
        run.frame();
        run.frame();
        REQUIRE(run.sent_rows() == 16);
        const auto initial = MorphRun::sent_values(run.sent[0]);

        for (int i = 0; i < 91; ++i) {
            const auto& waiting = run.frame();
            CHECK(waiting.source_gate.missing == "sources.tensor(eval_result)");
            REQUIRE(run.sent.empty());
        }
        if (rescan) {
            run.in.states["rescan_seq"] = 1;
            run.frame();
            CHECK(run.sent.empty());
        }

        const auto& retry = run.frame();
        CHECK(retry.missing_sources.empty());
        REQUIRE(run.sent_rows() == 1);
        CHECK(run.in.states.value("progress_label", std::string()) == "Scanning 16 of 39");
        const auto drain = MorphRun::sent_values(run.sent[0]);
        REQUIRE(std::equal(drain.begin(), drain.end(), initial.begin()));
        run.reply(drain, 100, -1);
        run.frame();
        CHECK(run.in.states.value("bars_drawn", 0) == 0);
        REQUIRE(run.sent_rows() == 16);
        const auto fresh = MorphRun::sent_values(run.sent[0]);
        CHECK(fresh == initial);
        run.reply(fresh, 100, 8);
        run.frame();
        CHECK(run.in.states.value("bars_drawn", 0) > 0);
        CHECK(run.sent_rows() == 28);
    }
}

TEST_CASE("Morph rechecks the input when the reply generation changes") {
    MorphRun run;
    run.frame();
    run.frame();
    REQUIRE(run.sent_rows() == 16);
    const auto request = MorphRun::sent_values(run.sent[0]);
    run.reply(request, 100, 8);
    run.in.tensors["eval_output"].shape = {1, 10};
    run.in.tensors["eval_output"].values.resize(10);
    run.frame();
    CHECK(run.in.states.value("bars_drawn", 0) == 0);
    auto different = request;
    different[100] += 0.001;
    run.reply(different, 100, 8);
    run.frame();
    CHECK(run.in.states.value("bars_drawn", 0) == 0);
    CHECK(run.in.states.value("flip_count", -1) == 0);
    CHECK(run.sent.empty());
    run.reply(request, 100, 8);
    run.frame();
    CHECK(run.in.states.value("bars_drawn", 0) > 0);
    CHECK(run.sent_rows() == 28);
}

TEST_CASE("Morph restarts the scan when the flip leaves its bracket and keeps the shown curve") {
    MorphRun run;
    run.frame();
    run.frame();
    REQUIRE(run.sent_rows() == 16);
    run.reply(MorphRun::sent_values(run.sent[0]), 101, 8);
    run.frame();
    REQUIRE(run.sent_rows() == 28);
    // The second reply has no change of class anywhere, so the bracket of the first reply holds no flip.
    run.reply(MorphRun::sent_values(run.sent[0]), 102, -1);
    run.frame();
    CHECK(run.in.states.value("test_curve_step", -1) == 102);
    CHECK(run.in.states.value("test_samples", 0) == 27);
    // The scan starts again from the coarse sweep, and the curve of the second reply stays on show.
    CHECK(run.sent_rows() == 16);
    run.frame();
    CHECK(run.in.states.value("test_curve_step", -1) == 102);
}

TEST_CASE("Morph keeps the last scored block and bars while a new alpha waits, and sends the newest alpha at once") {
    MorphRun run;
    run.settle(100);
    const double scored = run.in.states.value("test_scored_alpha", -1.0);
    REQUIRE(scored == doctest::Approx(0.48));
    run.in.states["morph_alpha"] = 0.30;
    const int bars_before = run.in.states.value("bars_drawn", 0);
    run.frame();
    REQUIRE(run.sent.size() == 1);
    CHECK(run.sent_rows() == 1);
    const auto first_request = MorphRun::sent_values(run.sent[0]);
    run.in.states["morph_alpha"] = 0.31;
    for (int i = 0; i < 5; ++i) {
        run.frame();
        CHECK(run.sent.empty());
        CHECK(run.in.states.value("bars_drawn", 0) > bars_before + i);
        CHECK(run.in.states.value("bars_pred", -1) >= 0);
        CHECK(run.in.states.value("test_scored_alpha", -1.0) == doctest::Approx(0.48));
    }
    // The reply of the first request is shown at once, and the newest alpha goes out in the same frame.
    run.reply(first_request, 100, -1);
    run.frame();
    CHECK(run.in.states.value("test_scored_alpha", -1.0) == doctest::Approx(0.30));
    REQUIRE(run.sent.size() == 1);
    const auto second_request = MorphRun::sent_values(run.sent[0]);
    CHECK(second_request != first_request);
    // A reply that echoes the older request does not answer the newer one.
    run.reply(first_request, 100, -1);
    run.frame();
    CHECK(run.in.states.value("test_scored_alpha", -1.0) == doctest::Approx(0.30));
    run.reply(second_request, 100, -1);
    run.frame();
    CHECK(run.in.states.value("test_scored_alpha", -1.0) == doctest::Approx(0.31));
}

TEST_CASE("Morph refuses a reply whose echoed input differs by less than the old tolerance") {
    MorphRun run;
    run.settle(100);
    run.in.states["morph_alpha"] = 0.50;
    run.frame();
    REQUIRE(run.sent.size() == 1);
    auto echoed = MorphRun::sent_values(run.sent[0]);
    // One pixel differs by 0.001, well inside the tolerance of 0.03 of the old fingerprint.
    echoed[100] += 0.001;
    run.reply(echoed, 100, -1);
    for (int i = 0; i < 3; ++i) run.frame();
    CHECK(run.in.states.value("test_scored_alpha", -1.0) == doctest::Approx(0.48));
}

TEST_CASE("Morph drops every result of the old input in the frame of a new pair") {
    MorphRun run;
    run.settle(100);
    REQUIRE(run.in.states.value("bars_pred", -1) >= 0);
    REQUIRE(run.in.states.value("flip_count", 0) > 0);
    run.in.states["digit_b"] = 33;
    const int bars_before = run.in.states.value("bars_drawn", 0);
    const auto& out = run.frame();
    bool cleared_alpha = false;
    bool cleared_count = false;
    for (const auto& write : out.state_writes) {
        if (write.id == "flip_alpha" && write.value.get<double>() == -1.0) cleared_alpha = true;
        if (write.id == "flip_count" && write.value.get<int>() == 0) cleared_count = true;
    }
    CHECK(cleared_alpha);
    CHECK(cleared_count);
    // The bars of the old input are not drawn in that frame, and the new input starts its own scan.
    CHECK(run.in.states.value("bars_drawn", 0) == bars_before);
    CHECK(run.sent.empty());
    run.frame();
    REQUIRE(run.sent.size() == 1);
    CHECK(run.sent_rows() == 16);
}

TEST_CASE("Morph clears scores when the blend mode changes") {
    MorphRun run;
    run.settle(100);
    REQUIRE(run.in.states.value("bars_pred", -1) >= 0);
    const int bars_before = run.in.states.value("bars_drawn", 0);
    run.in.states["morph_mode"] = "sharp";
    run.frame();
    CHECK(run.in.states.value("bars_drawn", 0) == bars_before);
    CHECK(run.in.states.value("flip_count", -1) == 0);
    CHECK(run.sent.empty());
}

TEST_CASE("Morph idle frames recompute nothing and send nothing") {
    MorphRun run;
    run.settle(100);
    for (int i = 0; i < 4; ++i) run.frame();
    std::vector<std::uint64_t> steps;
    for (int i = 0; i < 40; ++i) {
        const auto& out = run.frame();
        CHECK(out.commands.empty());
        steps.push_back(out.steps_used);
    }
    for (std::size_t i = 1; i < steps.size(); ++i) CHECK(steps[i] == steps[0]);
    // A change of alpha costs more than an idle frame, which shows that the count sees the work.
    run.in.states["morph_alpha"] = 0.30;
    CHECK(run.frame().steps_used > steps[0]);
}

TEST_CASE("Morph retains the blend and sweep caches on idle frames") {
    MorphRun run(probed_morph_source(true));
    run.settle(100);
    const std::vector<std::string> rebuilds = {
        "test_blend_computed", "test_sweep_prepared", "test_filmstrip_rebuilt", "test_plot_rebuilt",
    };
    for (const auto& id : rebuilds) REQUIRE(run.in.states.value(id, false));
    for (int i = 0; i < 40; ++i) {
        const auto& out = run.frame();
        CHECK(out.commands.empty());
        for (const auto& id : rebuilds) {
            CHECK(std::none_of(out.state_writes.begin(), out.state_writes.end(),
                [&](const auto& write) { return write.id == id; }));
        }
    }
    run.in.states["morph_alpha"] = 0.30;
    const auto& out = run.frame();
    CHECK(std::any_of(out.state_writes.begin(), out.state_writes.end(),
        [](const auto& write) { return write.id == "test_blend_computed"; }));
    CHECK(run.sent_rows() == 1);
}

TEST_CASE("Morph sends nothing in a read-only view and shows a stored reply of its input") {
    MorphRun run;
    run.in.can_evaluate = false;
    for (int i = 0; i < 60; ++i) {
        run.frame();
        CHECK(run.sent.empty());
    }
    CHECK(run.in.states.value("test_scored_alpha", -1.0) == -1.0);
    // A recorded reply of one row at the same alpha: the piece shows it without asking for it.
    const auto& bank = run.in.tensors.at("bank").values;
    std::vector<double> row(784);
    for (int py = 0; py < 28; ++py) {
        for (int px = 0; px < 28; ++px) {
            const double a = bank[static_cast<std::size_t>((4 * 28 + py) * 224 + px)];
            const double b = bank[static_cast<std::size_t>((9 * 28 + py) * 224 + px)];
            const double v = (a * (1.0 - 0.48) + b * 0.48 - 0.1307) * (1.0 / 0.3081);
            row[static_cast<std::size_t>(py * 28 + px)] = static_cast<double>(static_cast<float>(v));
        }
    }
    run.in.states["morph_alpha"] = 0.30;
    run.frame();
    run.reply(row, 100, -1);
    run.frame();
    CHECK(run.in.states.value("test_scored_alpha", -1.0) == -1.0);
    // The same stored generation becomes relevant when the control returns to its alpha.
    run.in.states["morph_alpha"] = 0.48;
    for (int i = 0; i < 5; ++i) {
        run.frame();
        CHECK(run.sent.empty());
    }
    CHECK(run.in.states.value("test_scored_alpha", -1.0) == doctest::Approx(0.48));
}

TEST_CASE("Morph sends nothing while the cursor is held") {
    MorphRun run;
    run.in.cursor.live = false;
    for (int i = 0; i < 30; ++i) {
        run.frame();
        CHECK(run.sent.empty());
    }
}


TEST_CASE("Morph shows the standard progress bar with the rows of the scan until the first reply of a new input") {
    MorphRun run;
    run.frame();
    const auto& out = run.frame();
    REQUIRE(run.sent_rows() == 16);
    // No result of this input exists: the known parts are drawn, the progress bar names the rows, and no bars show.
    CHECK(out.canvas_primitives_drawn > 0u);
    CHECK(run.in.states.value("progress_drawn", 0) >= 1);
    CHECK(run.in.states.value("progress_fraction", 0.0) == doctest::Approx(16.0 / 39.0));
    CHECK(run.in.states.value("progress_label", std::string()) == "Scanning 16 of 39");
    CHECK(run.in.states.value("bars_drawn", 0) == 0);
    const int drawn = run.in.states.value("progress_drawn", 0);
    run.reply(MorphRun::sent_values(run.sent[0]), 100, 8);
    run.frame();
    run.frame();
    // The first complete reply replaces the bar with the curve and the bars in one step.
    CHECK(run.in.states.value("test_samples", 0) == 15);
    CHECK(run.in.states.value("bars_drawn", 0) >= 1);
    CHECK(run.in.states.value("progress_drawn", 0) <= drawn + 1);
    // A new pair removes the old result again, and the bar comes back.
    run.in.states["digit_b"] = 33;
    const int before = run.in.states.value("progress_drawn", 0);
    run.frame();
    run.frame();
    CHECK(run.in.states.value("progress_drawn", 0) > before);
}

TEST_CASE("Morph source has no piece-drawn waiting text") {
    const std::string source = probed_morph_source();
    CHECK(source.find("Evaluating") == std::string::npos);
    CHECK(source.find("Waiting for") == std::string::npos);
    CHECK(source.find("Waiting for live probabilities") == std::string::npos);
}

TEST_CASE("Morph draws plot furniture and cursor during scan and adds all curves in one frame") {
    std::string source = probed_morph_source();
    auto replace_once = [&](const std::string& from, const std::string& to) {
        const auto at = source.find(from);
        REQUIRE_MESSAGE(at != std::string::npos, from);
        source.replace(at, from.size(), to);
    };
    auto replace_all = [&](const std::string& from, const std::string& to) {
        std::size_t count = 0;
        std::size_t pos = 0;
        while ((pos = source.find(from, pos)) != std::string::npos) {
            source.replace(pos, from.size(), to);
            pos += to.size();
            ++count;
        }
        REQUIRE_MESSAGE(count > 0u, from);
    };
    replace_once("draw = function(ctx: UiContext): ()\n",
                 "draw = function(ctx: UiContext): ()\n"
                 "        frame_plot_begins = 0\n"
                 "        frame_drag_lines = 0\n"
                 "        frame_plot_lines = 0\n"
                 "        state.set(\"plot_begins_frame\", 0)\n"
                 "        state.set(\"drag_lines_frame\", 0)\n"
                 "        state.set(\"plot_lines_frame\", 0)\n");
    replace_once("if plot.begin(plot_title,", "if observe_plot_begin(plot_title,");
    replace_once("plot.drag_line_x(1, cur_alpha,", "observe_drag_line_x(1, cur_alpha,");
    replace_all("plot.line(", "observe_plot_line(");
    source.insert(source.find("\n") + 1, R"(
local frame_plot_begins = 0
local frame_drag_lines = 0
local frame_plot_lines = 0
local function observe_plot_begin(title: string, opts: any): boolean
    frame_plot_begins += 1
    state.set("plot_begins_frame", frame_plot_begins)
    return plot.begin(title, opts)
end
local function observe_drag_line_x(id: number, x: number, opts: any): (number, boolean)
    frame_drag_lines += 1
    state.set("drag_lines_frame", frame_drag_lines)
    return plot.drag_line_x(id, x, opts)
end
local function observe_plot_line(label: string, xs: { number }, ys: { number }, opts: any): ()
    frame_plot_lines += 1
    state.set("plot_lines_frame", frame_plot_lines)
    state.set("plot_first_alpha", xs[1])
    state.set("plot_last_alpha", xs[#xs])
    state.set("plot_sample_count", #xs)
    plot.line(label, xs, ys, opts)
end
)");

    MorphRun run;
    run.host.set_piece("morph_scan_curves", "morph_scan_curves", source);
    REQUIRE_MESSAGE(run.host.diagnostic().ok(), run.host.diagnostic().message);

    // Frame 1 (pair setup) and Frame 2 (16-row coarse scan dispatched): plot furniture and cursor show, zero curves.
    const auto& out1 = run.frame();
    CHECK(run.in.states.value("plot_begins_frame", 0) == 1);
    CHECK(run.in.states.value("drag_lines_frame", 0) == 1);
    CHECK(run.in.states.value("plot_lines_frame", 0) == 0);
    CHECK(out1.plot_points_drawn == 0u);

    const auto& out2 = run.frame();
    REQUIRE(run.sent_rows() == 16);
    CHECK(run.in.states.value("plot_begins_frame", 0) == 1);
    CHECK(run.in.states.value("drag_lines_frame", 0) == 1);
    CHECK(run.in.states.value("plot_lines_frame", 0) == 0);
    CHECK(out2.plot_points_drawn == 0u);
    CHECK(run.in.states.value("progress_drawn", 0) >= 1);
    CHECK(run.in.states.value("bars_drawn", 0) == 0);

    // On the exact frame the full [0, 1] sweep reply arrives, all curves appear together in one frame.
    run.reply(MorphRun::sent_values(run.sent[0]), 100, 8);
    const auto& out3 = run.frame();
    CHECK(run.in.states.value("plot_begins_frame", 0) == 1);
    CHECK(run.in.states.value("drag_lines_frame", 0) == 1);
    CHECK(run.in.states.value("plot_lines_frame", 0) >= 2);
    CHECK(out3.plot_points_drawn > 0u);
    CHECK(run.in.states.value("plot_first_alpha", -1.0) == doctest::Approx(0.0));
    CHECK(run.in.states.value("plot_last_alpha", -1.0) == doctest::Approx(1.0));
    CHECK(run.in.states.value("plot_sample_count", 0) == 15);
    CHECK(run.in.states.value("test_samples", 0) == 15);
    CHECK(run.in.states.value("bars_drawn", 0) >= 1);

    // Refinement replies replace the complete range in one frame, without a partial curve in between.
    for (const int rows : {28, 39}) {
        for (int i = 0; i < 10 && run.sent.empty(); ++i) {
            run.frame();
            CHECK(run.in.states.value("plot_first_alpha", -1.0) == doctest::Approx(0.0));
            CHECK(run.in.states.value("plot_last_alpha", -1.0) == doctest::Approx(1.0));
        }
        REQUIRE(run.sent_rows() == static_cast<std::size_t>(rows));
        run.reply(MorphRun::sent_values(run.sent[0]), 100, rows / 2);
        run.frame();
        CHECK(run.in.states.value("plot_lines_frame", 0) >= 2);
        CHECK(run.in.states.value("plot_first_alpha", -1.0) == doctest::Approx(0.0));
        CHECK(run.in.states.value("plot_last_alpha", -1.0) == doctest::Approx(1.0));
        CHECK(run.in.states.value("plot_sample_count", 0) == rows - 1);
    }

    // Switching digit pair clears every curve immediately while keeping the plot frame and cursor visible.
    run.in.states["digit_b"] = 33;
    const auto& out4 = run.frame();
    CHECK(run.in.states.value("plot_begins_frame", 0) == 1);
    CHECK(run.in.states.value("drag_lines_frame", 0) == 1);
    CHECK(run.in.states.value("plot_lines_frame", 0) == 0);
    CHECK(out4.plot_points_drawn == 0u);
    for (const auto& change : {std::pair{"morph_mode", nlohmann::json("sharp")},
                               std::pair{"rescan_seq", nlohmann::json(1)}}) {
        run.in.states[change.first] = change.second;
        const auto& reset = run.frame();
        CHECK(run.in.states.value("plot_begins_frame", 0) == 1);
        CHECK(run.in.states.value("drag_lines_frame", 0) == 1);
        CHECK(run.in.states.value("plot_lines_frame", 0) == 0);
        CHECK(reset.plot_points_drawn == 0u);
    }
}

TEST_CASE("Morph replaces the complete filmstrip after an input reset") {
    std::string source = probed_morph_source();
    const std::string draw = "draw = function(ctx: UiContext): ()\n";
    const auto draw_at = source.find(draw);
    REQUIRE(draw_at != std::string::npos);
    source.insert(draw_at + draw.size(), "        state.set(\"film_images_frame\", 0)\n");
    const std::string image = "canvas.image(tx + 1, ty + 1, tile_s - 2, tile_s - 2, film_tds[i], {";
    const auto image_at = source.find(image);
    REQUIRE(image_at != std::string::npos);
    source.insert(image_at, "state.set(\"film_images_frame\", i)\n                ");
    MorphRun run;
    run.host.set_piece("morph_film_reset", "morph_film_reset", source);
    REQUIRE_MESSAGE(run.host.diagnostic().ok(), run.host.diagnostic().message);
    for (int i = 0; i < 5; ++i) run.frame();
    REQUIRE(run.in.states.value("film_images_frame", 0) == 9);
    for (const auto& change : {std::pair{"digit_b", nlohmann::json(33)},
                               std::pair{"morph_mode", nlohmann::json("sharp")},
                               std::pair{"rescan_seq", nlohmann::json(1)}}) {
        run.in.states[change.first] = change.second;
        for (int frame = 0; frame < 3; ++frame) {
            run.frame();
            CHECK(run.in.states.value("film_images_frame", -1) == 0);
        }
        run.frame();
        CHECK(run.in.states.value("film_images_frame", 0) == 9);
    }
}

TEST_CASE("Morph keeps identical layout rectangles before and after scan with no scrollbar at 960x600") {
    std::string source = probed_morph_source();
    const std::string cite = "ui.text_muted(\"Linear blend: mixup, Zhang et al. (ICLR 2018)\")";
    const auto at = source.find(cite);
    REQUIRE(at != std::string::npos);
    source.replace(at, cite.size(),
                   "local _, _cite_before = ui.avail_size()\n"
                   "            state.set(\"cite_avail_before\", _cite_before)\n"
                   "            " + cite + "\n"
                   "            local _, _cite_after = ui.avail_size()\n"
                   "            state.set(\"cite_avail_after\", _cite_after)");

    auto find_widget = [](const std::vector<caliper_ui::UiWidgetRect>& widgets,
                          std::string_view kind,
                          std::string_view label) -> std::array<float, 4> {
        for (const auto& w : widgets) {
            if (w.kind == kind && w.label == label) return w.rect;
        }
        FAIL("Missing widget kind=" << kind << " label=" << label);
        return {};
    };
    auto find_kind = [](const std::vector<caliper_ui::UiWidgetRect>& widgets,
                        std::string_view kind) -> std::array<float, 4> {
        for (const auto& w : widgets) {
            if (w.kind == kind) return w.rect;
        }
        FAIL("Missing widget kind=" << kind);
        return {};
    };

    struct LayoutSize {
        const char* name;
        float panel_w;
        float panel_h;
        bool expect_min_plot;
    };
    // Panel sizes matching morph_stage (72% width minus header/padding) inside 960x600 and 1440x900 windows.
    // At 960x600 (panel 688x542), plot_h hits its 92.0 minimum while keeping zero vertical scrollbar.
    const LayoutSize sizes[] = {
        {"960x600", 688.0f, 542.0f, true},
        {"1440x900", 1036.0f, 872.0f, false},
    };

    for (const auto& sz : sizes) {
        CAPTURE(sz.name);
        HeadlessImGui ui;
        caliper_ui::UiPanelHost host;
        host.set_piece("morph_layout", "morph_layout", source);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
        auto in = make_exemplar_input("morph_boundary_stage");

        auto step_frame = [&](float& scroll_max_y) {
            ImGuiIO& io = ImGui::GetIO();
            io.DisplaySize = ImVec2(sz.panel_w, sz.panel_h);
            io.DeltaTime = 1.0f / 60.0f;
            ImGui::NewFrame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(sz.panel_w, sz.panel_h));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
            ImGui::Begin("Morph Layout", nullptr,
                         ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                             ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar);
            in.frame++;
            const auto out = host.draw(ImVec2(0.0f, 0.0f), ImVec2(sz.panel_w, sz.panel_h),
                                       in, caliper_ui::sternbild_ui_look());
            scroll_max_y = 0.0f;
            if (ImGuiContext* g = ImGui::GetCurrentContext()) {
                for (ImGuiWindow* win : g->Windows) {
                    if (win && std::strstr(win->Name, "##ui_piece_body") != nullptr) {
                        scroll_max_y = win->ScrollMax.y;
                    }
                }
            }
            ImGui::End();
            ImGui::PopStyleVar();
            ImGui::Render();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            for (const auto& write : out.state_writes) in.states[write.id] = write.value;
            return out;
        };

        float scroll_scan = -1.0f;
        step_frame(scroll_scan);
        const auto out_scan = step_frame(scroll_scan);
        REQUIRE(out_scan.commands.size() == 1u);
        CHECK(in.states.value("progress_drawn", 0) >= 1);
        CHECK(in.states.value("bars_drawn", 0) == 0);
        CHECK(scroll_scan == doctest::Approx(0.0f));
        CHECK(out_scan.overlapping_text.empty());

        const auto hero_scan = find_widget(out_scan.widgets, "canvas", "hero_stage");
        const auto film_scan = find_widget(out_scan.widgets, "canvas", "filmstrip");
        const auto plot_scan = find_widget(out_scan.widgets, "plot", "Class Probabilities Across Blend");
        const auto prog_scan = find_kind(out_scan.widgets, "progress_bar");
        const double cite_before_scan = in.states.at("cite_avail_before").get<double>();
        const double cite_after_scan = in.states.at("cite_avail_after").get<double>();
        if (sz.expect_min_plot) CHECK(plot_scan[3] == doctest::Approx(92.0f));

        // Answer the 16-row coarse sweep so the plot curves and Live Probabilities bars appear.
        const auto req_vals = MorphRun::sent_values(out_scan.commands[0]);
        const std::size_t batch = req_vals.size() / 784u;
        REQUIRE(batch == 16u);
        caliper_ui::UiTensorData ev_in{{static_cast<std::int64_t>(batch), 1, 28, 28}, "f32", req_vals};
        caliper_ui::UiTensorData probs{{static_cast<std::int64_t>(batch), 10}, "f32", std::vector<double>(batch * 10u, 0.02)};
        caliper_ui::UiTensorData logits = probs;
        for (std::size_t b = 0; b < batch; ++b) {
            const std::size_t cls = b >= 8u ? 9u : 4u;
            probs.values[b * 10u + cls] = 0.82;
            logits.values[b * 10u + cls] = 4.0;
        }
        auto paired = make_classification_tensor(ev_in, probs, 100);
        paired.generation = in.tensors["eval_result"].generation + 1;
        in.tensors["eval_result"] = std::move(paired);
        in.tensors["eval_input"] = std::move(ev_in);
        in.tensors["eval_probs"] = std::move(probs);
        in.tensors["eval_output"] = std::move(logits);
        in.tensors["eval_fc1"] = make_synthetic_tensor({static_cast<std::int64_t>(batch), 128}, 1.0, 0.3);

        float scroll_done = -1.0f;
        step_frame(scroll_done);
        const auto out_done = step_frame(scroll_done);
        CHECK(in.states.value("bars_drawn", 0) >= 1);
        CHECK(scroll_done == doctest::Approx(0.0f));
        CHECK(out_done.overlapping_text.empty());

        const auto hero_done = find_widget(out_done.widgets, "canvas", "hero_stage");
        const auto film_done = find_widget(out_done.widgets, "canvas", "filmstrip");
        const auto plot_done = find_widget(out_done.widgets, "plot", "Class Probabilities Across Blend");
        const auto bars_done = find_widget(out_done.widgets, "canvas", "prob_bars");
        const double cite_before_done = in.states.at("cite_avail_before").get<double>();
        const double cite_after_done = in.states.at("cite_avail_after").get<double>();

        for (int i = 0; i < 4; ++i) {
            CHECK(hero_done[i] == doctest::Approx(hero_scan[i]));
            CHECK(film_done[i] == doctest::Approx(film_scan[i]));
            CHECK(plot_done[i] == doctest::Approx(plot_scan[i]));
        }
        if (sz.expect_min_plot) CHECK(plot_done[3] == doctest::Approx(92.0f));
        CHECK(bars_done[3] == doctest::Approx(84.0f));
        CHECK(prog_scan[1] >= bars_done[1]);
        CHECK(prog_scan[1] + prog_scan[3] <= bars_done[1] + bars_done[3]);
        CHECK(cite_before_done == doctest::Approx(cite_before_scan));
        CHECK(cite_after_done == doctest::Approx(cite_after_scan));
    }
}

TEST_CASE("ui_piece soak: 2,000 frames on every MNIST exemplar shows zero refusals and flat post-GC heap" * doctest::test_suite("nightly")) {
    const std::filesystem::path root(CALIPER_TEST_SOURCE_ROOT);
    const std::vector<std::string> exemplars = {
        "conv_layer_maps",
        "dense_layer_response",
        "digit_draw_pad",
        "mnist_class_axes",
        "mnist_digit_inspector",
        "morph_boundary_stage",
        "morph_digit_selector",
        "pool_and_channel_detail",
        "digit_occlusion",
        "mnist_probe_scores",
        "spatial_robustness",
        "stroke_evidence",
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
        std::string version = "1";
        if (probe) version = "8";
        else if (piece == "digit_draw_pad") version = "4";
        else if (name == "morph_boundary_stage") version = "5";
        else if (name == "morph_digit_selector") version = "3";
        else if (name == "mnist_probe_scores") version = "4";
        else if (name == "spatial_robustness") version = "2";
        else if (piece == "conv_layer_maps" || piece == "pool_and_channel_detail" || piece == "dense_layer_response") version = "2";
        else if (piece == "mnist_class_axes") version = "5";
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

TEST_CASE("Decision Boundary v5 keeps the previous complete curve, filmstrip, and bars across pair and mode recomputes and swaps in one frame") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) /
        "examples/mnist/pieces/morph_boundary_stage/5/ui.luau";
    std::string source = read_file_text(path);
    auto replace_once = [&](const std::string& from, const std::string& to) {
        const auto at = source.find(from);
        REQUIRE_MESSAGE(at != std::string::npos, from);
        source.replace(at, from.size(), to);
    };
    replace_once("class_bars.draw(0, 0, cw, bars_h,", "observe_bars(0, 0, cw, bars_h,");
    replace_once("ui.progress_bar(rows / SCAN_ROWS_MAX,", "observe_progress(rows / SCAN_ROWS_MAX,");
    replace_once("\tscored_step = result.values[1]\n",
                 "\tscored_step = result.values[1]\n\tstate.set(\"test_scored_alpha\", alpha)\n");
    replace_once("\tcurve_step = work_curve_step\n\tcurve_version += 1\n",
                 "\tcurve_step = work_curve_step\n\tcurve_version += 1\n"
                 "\tstate.set(\"test_samples\", #samples)\n\tstate.set(\"test_curve_step\", curve_step)\n");
    const std::string draw_hdr = "draw = function(ctx: UiContext): ()\n";
    const auto draw_at = source.find(draw_hdr);
    REQUIRE(draw_at != std::string::npos);
    source.insert(draw_at + draw_hdr.size(),
                  "        state.set(\"film_images_frame\", 0)\n"
                  "        state.set(\"bars_this_frame\", 0)\n"
                  "        state.set(\"progress_this_frame\", 0)\n");
    const std::string film_img = "canvas.image(tx + 1, ty + 1, tile_s - 2, tile_s - 2, shown_film_tds[i], {";
    const auto film_at = source.find(film_img);
    REQUIRE(film_at != std::string::npos);
    source.insert(film_at,
                  "state.set(\"film_images_frame\", i)\n"
                  "                if i == 5 then state.set(\"film_mid_sum\", shown_film_tds[5].values[1] + shown_film_tds[5].values[200] + shown_film_tds[5].values[400]) end\n"
                  "                ");
    source.insert(source.find("\n") + 1, R"(
local bars_count = 0
local function observe_bars(x: number, y: number, w: number, h: number, values: any, opts: any): ()
    bars_count += 1
    state.set("bars_drawn", bars_count)
    state.set("bars_this_frame", 1)
    state.set("bars_pred", opts.pred_class or -1)
    class_bars.draw(x, y, w, h, values, opts)
end
local progress_count = 0
local function observe_progress(fraction: number, label: string): ()
    progress_count += 1
    state.set("progress_drawn", progress_count)
    state.set("progress_this_frame", 1)
    ui.progress_bar(fraction, label)
end
)");

    MorphRun run(source);
    run.settle(100);
    REQUIRE(run.in.states.value("test_samples", 0) == 38);
    REQUIRE(run.in.states.value("film_images_frame", 0) == 9);
    REQUIRE(run.in.states.value("bars_this_frame", 0) == 1);
    const double initial_flip = run.in.states.at("flip_alpha").get<double>();
    const double initial_film_sum = run.in.states.at("film_mid_sum").get<double>();
    REQUIRE(initial_flip > 0.0);

    // Switch target digit to slot 64 (class 8) and answer the 3-stage scan with a flip at an earlier row (row 3)
    // so the new exact crossing differs from initial_flip. Across every intermediate frame (pair setup, 3-frame
    // filmstrip rebuild, stage 1 coarse reply, stage 2 refinement reply), the previous complete curve, all 9
    // filmstrip tile pixels, and the bottom class bars stay on screen with zero ui.progress_bar calls.
    run.in.states["digit_b"] = 64;
    std::vector<std::size_t> stages;
    bool swapped = false;
    for (int f = 0; f < 30; ++f) {
        const auto& out = run.frame();
        CHECK(out.plot_points_drawn > 0u);
        CHECK(run.in.states.value("film_images_frame", 0) == 9);
        CHECK(run.in.states.value("bars_this_frame", 0) == 1);
        CHECK(run.in.states.value("progress_this_frame", 0) == 0);

        const double cur_flip = run.in.states.at("flip_alpha").get<double>();
        if (stages.size() < 3) {
            CHECK(cur_flip == doctest::Approx(initial_flip));
            CHECK(run.in.states.at("film_mid_sum").get<double>() == doctest::Approx(initial_film_sum));
        }
        if (!run.sent.empty()) {
            const std::size_t rows = run.sent_rows();
            if (rows > 1) {
                stages.push_back(rows);
                run.reply(MorphRun::sent_values(run.sent[0]), 105, 3);
                if (stages.size() == 3) {
                    const auto& swap_out = run.frame();
                    CHECK(swap_out.plot_points_drawn > 0u);
                    CHECK(run.in.states.value("film_images_frame", 0) == 9);
                    CHECK(run.in.states.value("bars_this_frame", 0) == 1);
                    CHECK(run.in.states.value("progress_this_frame", 0) == 0);
                    CHECK(run.in.states.value("test_curve_step", -1) == 105);
                    CHECK(run.in.states.at("flip_alpha").get<double>() != doctest::Approx(initial_flip));
                    CHECK(run.in.states.at("film_mid_sum").get<double>() != doctest::Approx(initial_film_sum));
                    swapped = true;
                    break;
                }
            }
        }
    }
    REQUIRE(stages.size() == 3);
    CHECK(stages[0] == 16);
    CHECK(stages[1] == 28);
    CHECK(stages[2] == 39);
    CHECK(swapped);

    // Also switch blend mode to "sharp" while the post-scan 1-row live refresh is in flight,
    // verify the old live request retires cleanly without blanking, and verify the retained curve,
    // filmstrip pixels, and bars stay intact until stage 3 of the "sharp" scan swaps in one frame.
    std::vector<double> trailing_live;
    if (!run.sent.empty() && run.sent_rows() == 1) {
        trailing_live = MorphRun::sent_values(run.sent[0]);
    }
    const double pair_flip = run.in.states.at("flip_alpha").get<double>();
    const double pair_film_sum = run.in.states.at("film_mid_sum").get<double>();
    run.in.states["morph_mode"] = "sharp";
    if (!trailing_live.empty()) {
        const auto& hold_out = run.frame();
        CHECK(hold_out.plot_points_drawn > 0u);
        CHECK(run.in.states.value("film_images_frame", 0) == 9);
        CHECK(run.in.states.value("bars_this_frame", 0) == 1);
        CHECK(run.in.states.value("progress_this_frame", 0) == 0);
        CHECK(run.sent.empty());
        run.reply(trailing_live, 105, -1);
    }
    std::vector<std::size_t> mode_stages;
    bool mode_swapped = false;
    for (int f = 0; f < 30; ++f) {
        const auto& out = run.frame();
        CHECK(out.plot_points_drawn > 0u);
        CHECK(run.in.states.value("film_images_frame", 0) == 9);
        CHECK(run.in.states.value("bars_this_frame", 0) == 1);
        CHECK(run.in.states.value("progress_this_frame", 0) == 0);
        if (mode_stages.size() < 3) {
            CHECK(run.in.states.at("flip_alpha").get<double>() == doctest::Approx(pair_flip));
            CHECK(run.in.states.at("film_mid_sum").get<double>() == doctest::Approx(pair_film_sum));
        }
        if (!run.sent.empty()) {
            const std::size_t rows = run.sent_rows();
            if (rows > 1) {
                mode_stages.push_back(rows);
                run.reply(MorphRun::sent_values(run.sent[0]), 110, 11);
                if (mode_stages.size() == 3) {
                    const auto& swap_out = run.frame();
                    CHECK(swap_out.plot_points_drawn > 0u);
                    CHECK(run.in.states.value("film_images_frame", 0) == 9);
                    CHECK(run.in.states.value("bars_this_frame", 0) == 1);
                    CHECK(run.in.states.value("progress_this_frame", 0) == 0);
                    CHECK(run.in.states.value("test_curve_step", -1) == 110);
                    CHECK(run.in.states.at("flip_alpha").get<double>() != doctest::Approx(pair_flip));
                    CHECK(run.in.states.at("film_mid_sum").get<double>() != doctest::Approx(pair_film_sum));
                    mode_swapped = true;
                    break;
                }
            }
        }
    }
    REQUIRE(mode_stages.size() == 3);
    CHECK(mode_swapped);

    // Run restart through run_state == "none" for two frames while cursor.latest still holds step 110:
    // must dispatch zero requests and draw zero progress bars during "none", then accept step 0 immediately on "running".
    run.in.cursor.live = true;
    run.in.cursor.latest = 110;
    run.in.run_state = "none";
    for (int f = 0; f < 2; ++f) {
        const auto& none_out = run.frame();
        CHECK(none_out.commands.empty());
        CHECK(run.in.states.value("progress_this_frame", -1) == 0);
        CHECK(run.in.states.value("bars_this_frame", -1) == 0);
    }
    run.in.run_state = "running";
    run.in.step = 0;
    run.in.cursor.step = 0;
    run.in.cursor.latest = 0;
    run.frame();
    REQUIRE(run.sent_rows() == 16);
    run.reply(MorphRun::sent_values(run.sent[0]), 0, 8);
    run.frame();
    CHECK(run.in.states.value("test_curve_step", -1) == 0);
    CHECK(run.in.states.value("test_samples", 0) == 15);
}

TEST_CASE("ui_piece soak: 2,000 frames on digit_draw_pad@5 and stroke_evidence@2 shows zero refusals and flat post-GC heap" * doctest::test_suite("nightly")) {
    const std::filesystem::path root(CALIPER_TEST_SOURCE_ROOT);
    struct VersionedPiece {
        const char* name;
        const char* version;
    };
    const VersionedPiece kPieces[] = {
        {"digit_draw_pad", "5"},
        {"stroke_evidence", "2"},
    };

    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    constexpr int kWarmupFrames = 20;
    constexpr int kSoakFrames = 2000;
    constexpr std::size_t kLiveHeapDriftBytes = 2u * 1024u;

    for (const VersionedPiece& piece : kPieces) {
        const std::string name = std::string(piece.name) + "@" + piece.version;
        CAPTURE(name);
        const std::filesystem::path path =
            root / "examples" / "mnist" / "pieces" / piece.name / piece.version / "ui.luau";
        const std::string src = read_file_text(path);

        caliper_ui::UiPanelHost host;
        host.set_piece("soak_" + name, "sha256:soak_" + name, src);
        REQUIRE_MESSAGE(host.diagnostic().ok(),
                        name << ": " << host.diagnostic().code << ": " << host.diagnostic().message);

        caliper_ui::UiFrameInput in = make_exemplar_input(piece.name);
        for (int f = 1; f <= kWarmupFrames; ++f) {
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
        }

        const std::size_t warmup_heap = host.collect_garbage();
        std::size_t heap_500 = 0;
        std::size_t heap_1000 = 0;
        std::size_t heap_1500 = 0;

        for (int f = 1; f <= kSoakFrames; ++f) {
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(800.0f, 640.0f));
            ImGui::Begin(("Soak " + name).c_str());
            in.frame = static_cast<std::uint64_t>(kWarmupFrames + f);
            const auto out = host.draw(ImVec2(8.0f, 8.0f), ImVec2(768.0f, 608.0f), in, look);
            ImGui::End();
            ui.end_frame();
            if (!out.error.ok() || out.error_card) {
                FAIL_CHECK(name << " soak frame " << f << ": " << out.error.code << ": " << out.error.message);
                break;
            }
            service_synthetic_eval(out, in);
            if (f == 500) heap_500 = host.collect_garbage();
            if (f == 1000) heap_1000 = host.collect_garbage();
            if (f == 1500) heap_1500 = host.collect_garbage();
        }

        const std::size_t final_heap = host.collect_garbage();
        const std::size_t peak_heap = host.peak_memory_bytes();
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

TEST_CASE("ui_piece soak: paired stroke pieces process repeated input without refusal" * doctest::test_suite("nightly")) {
    const std::filesystem::path root(CALIPER_TEST_SOURCE_ROOT);
    struct VersionedPiece {
        const char* name;
        const char* version;
    };
    const VersionedPiece kPieces[] = {
        {"digit_draw_pad", "6"},
        {"stroke_evidence", "3"},
    };

    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    constexpr int kWarmupFrames = 20;
    constexpr int kSoakFrames = 2000;
    constexpr std::size_t kLiveHeapDriftBytes = 2u * 1024u;

    for (const VersionedPiece& piece : kPieces) {
        const std::string name = std::string(piece.name) + "@" + piece.version;
        CAPTURE(name);
        const std::filesystem::path path =
            root / "examples" / "mnist" / "pieces" / piece.name / piece.version / "ui.luau";
        const std::string src = read_file_text(path);

        caliper_ui::UiPanelHost host;
        host.set_piece("soak_" + name, "sha256:soak_" + name, src);
        REQUIRE_MESSAGE(host.diagnostic().ok(),
                        name << ": " << host.diagnostic().code << ": " << host.diagnostic().message);

        caliper_ui::UiFrameInput in = make_exemplar_input(piece.name);
        in.can_evaluate = true;
        if (std::string_view(piece.name) == "digit_draw_pad") {
            in.states["stamp_digit"] = 3;
            auto evidence = make_exemplar_input("stroke_evidence");
            in.tensors["eval_reply"] = evidence.tensors.at("eval_reply");
            in.bound_sources.push_back({"eval_reply", "eval_reply", caliper::SourceState::ready, 100,
                                        true, false, std::string(32, 'a'), {}});
        }
        if (std::string_view(piece.name) == "stroke_evidence") {
            for (auto& source : in.bound_sources)
                if (source.slot == "eval_reply") {
                    source.evaluation_id = std::string(32, 'a');
                    source.parent_evaluation.clear();
                }
        }
        int commands = 0;
        for (int f = 1; f <= kWarmupFrames; ++f) {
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
            commands += static_cast<int>(out.commands.size());
            service_synthetic_eval(out, in);
        }

        const std::size_t warmup_heap = host.collect_garbage();
        std::size_t heap_500 = 0;
        std::size_t heap_1000 = 0;
        std::size_t heap_1500 = 0;

        for (int f = 1; f <= kSoakFrames; ++f) {
            if (std::string_view(piece.name) == "digit_draw_pad" && f % 500 == 0)
                in.states["stamp_digit"] = (f / 500) % 10;
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(800.0f, 640.0f));
            ImGui::Begin(("Soak " + name).c_str());
            in.frame = static_cast<std::uint64_t>(kWarmupFrames + f);
            const auto out = host.draw(ImVec2(8.0f, 8.0f), ImVec2(768.0f, 608.0f), in, look);
            ImGui::End();
            ui.end_frame();
            if (!out.error.ok() || out.error_card) {
                FAIL_CHECK(name << " soak frame " << f << ": " << out.error.code << ": " << out.error.message);
                break;
            }
            commands += static_cast<int>(out.commands.size());
            service_synthetic_eval(out, in);
            if (f == 500) heap_500 = host.collect_garbage();
            if (f == 1000) heap_1000 = host.collect_garbage();
            if (f == 1500) heap_1500 = host.collect_garbage();
        }

        if (std::string_view(piece.name) == "digit_draw_pad") CHECK(commands > 0);
        const std::size_t final_heap = host.collect_garbage();
        const std::size_t peak_heap = host.peak_memory_bytes();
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
