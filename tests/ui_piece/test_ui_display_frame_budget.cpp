#include <doctest/doctest.h>

#include "test_clock.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_piece_input.h"

#include <imgui_internal.h>
#include <implot.h>
#include <implot3d.h>

#include <array>
#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

struct BudgetSurface {
    BudgetSurface() {
        ImGui::CreateContext();
        ImPlot::CreateContext();
        ImPlot3D::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = {640, 480};
        io.DeltaTime = 1.0f / 60.0f;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;
    }

    ~BudgetSurface() {
        ImPlot3D::DestroyContext();
        ImPlot::DestroyContext();
        ImGui::DestroyContext();
    }

    void begin(ImVec2 pointer = {-1.0f, -1.0f}, bool down = false) {
        ImGuiIO& io = ImGui::GetIO();
        if (pointer.x >= 0.0f && pointer.y >= 0.0f) {
            io.AddMousePosEvent(pointer.x, pointer.y);
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, down);
        }
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
        ImGui::Begin("##display_budget_test_surface", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove);
    }

    void end() {
        ImGui::End();
        ImGui::PopStyleVar();
        ImGui::Render();
        for (auto* texture : ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate ||
                texture->Status == ImTextureStatus_WantUpdates) {
                texture->SetTexID(reinterpret_cast<ImTextureID>(texture));
                texture->SetStatus(ImTextureStatus_OK);
            } else if (texture->Status == ImTextureStatus_WantDestroy) {
                texture->SetTexID(ImTextureID_Invalid);
                texture->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    }
};

template <class Draw, class Ready>
auto draw_until(const Draw& draw, const Ready& ready) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    auto out = draw();
    while (!ready(out) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        out = draw();
    }
    REQUIRE(ready(out));
    return out;
}

bool read_state_int(const caliper_ui::UiPanelDrawOutput& out, std::string_view id, int* value) {
    for (const auto& write : out.state_writes) {
        if (write.id == id && write.value.is_number()) {
            *value = write.value.get<int>();
            return true;
        }
    }
    return false;
}

struct ClockScene final : caliper_ui::UiSceneProvider {
    ScopedUiClock* clock = nullptr;
    int step_ms = 0;
    int requests = 0;
    int aborts = 0;
    int mask_begins = 0;
    int mask_commits = 0;
    int mask_aborts = 0;
    std::vector<std::string> log;
    std::function<void()> on_begin;

    void reset_counts() {
        requests = 0;
        aborts = 0;
        mask_begins = 0;
        mask_commits = 0;
        mask_aborts = 0;
        log.clear();
    }

    void record(const char* name) {
        ++requests;
        log.emplace_back(name);
        if (clock && step_ms > 0) clock->advance(step_ms);
    }

    bool begin_key_mask_frame() override {
        ++mask_begins;
        return true;
    }

    void finish_key_mask_frame(bool commit) override {
        if (commit) ++mask_commits;
        else ++mask_aborts;
    }

    BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
                               const caliper_ui::UiSceneOpts&, const caliper_ui::UiCanvasInput&,
                               const caliper_ui::UiLookColors&) override {
        if (on_begin) on_begin();
        record("begin");
        return {true, {}};
    }

    void stage_points(std::string_view id, const caliper_ui::UiScenePoints&) override {
        record(std::string(id).c_str());
    }

    void stage_lines(std::string_view id, const caliper_ui::UiSceneLines&) override {
        record(std::string(id).c_str());
    }

    std::pair<float, float> world_to_pixels(double x, double y, double) const override {
        return {static_cast<float>(x), static_cast<float>(y)};
    }

    std::tuple<double, double, double> pixels_to_world(float x, float y, double z) const override {
        return {x, y, z};
    }

    caliper_ui::UiSceneInput finish_viewport(ImDrawList*) override {
        record("finish");
        return {};
    }

    void abort_viewport() override { ++aborts; }
};

constexpr const char* kThreeRequestScenePiece = R"luau(
return { draw = function(_ctx: UiContext)
    if scene.begin("plot", 120, 60) then
        scene.points("pts", {xs = {1}, ys = {2}})
        scene.finish()
    end
    state.set("echo", state.get("turn"))
end }
)luau";

constexpr const char* kFiveRequestScenePiece = R"luau(
return { draw = function(_ctx: UiContext)
    if scene.begin("axes", 120, 60) then
        scene.lines("lines1", {xs = {0, 1}, ys = {0, 1}})
        scene.points("points", {xs = {1}, ys = {2}})
        scene.lines("lines2", {xs = {0, 2}, ys = {0, 2}})
        scene.finish()
    end
    state.set("echo", state.get("turn"))
end }
)luau";

}  // namespace

TEST_CASE("ui_piece: shared display-frame budget caps multi-panel waits deterministically") {
    using namespace caliper_ui;
    ScopedUiClock clock(0);
    BudgetSurface surface;
    std::array<ClockScene, 4> scenes;
    std::array<std::unique_ptr<UiPanelHost>, 4> hosts;
    std::array<UiFrameInput, 4> inputs;
    std::array<ImRect, 4> rects = {
        ImRect({10, 10}, {300, 220}),
        ImRect({320, 10}, {610, 220}),
        ImRect({10, 240}, {300, 460}),
        ImRect({320, 240}, {610, 460}),
    };
    UiFrameLimits limits;
    limits.quality_frame_ms = limits::kQualityFrameMs;
    for (int i = 0; i < 4; ++i) {
        scenes[i].clock = &clock;
        scenes[i].step_ms = 0;  // Zero cost during initial warmup.
        hosts[i] = std::make_unique<UiPanelHost>(UiPanelHost::Mode::Live);
        hosts[i]->set_scene_provider(&scenes[i]);
        const std::string id = "shared_p" + std::to_string(i);
        hosts[i]->set_piece(id, id, kThreeRequestScenePiece, limits);
        inputs[i].panel_id = id;
        inputs[i].states = {{"turn", 0}};
    }

    auto draw_all = [&](double frame_budget_ms, UiLiveFrameBudget* out_budget = nullptr) {
        UiLiveFrameBudget budget{frame_budget_ms};
        std::array<UiPanelDrawOutput, 4> outs;
        surface.begin();
        for (int i = 0; i < 4; ++i) {
            ++inputs[i].frame;
            outs[i] = hosts[i]->draw(rects[i].Min, rects[i].Max, inputs[i], {}, false, &budget);
            REQUIRE_MESSAGE(outs[i].error.ok(), outs[i].error.message);
        }
        surface.end();
        if (out_budget) *out_budget = budget;
        return outs;
    };

    // Warm up until all four workers have published frame 1 and returned to Idle.
    draw_until([&] {
        draw_all(1000.0);
        for (int i = 0; i < 4; ++i)
            if (hosts[i]->frames_drawn() < 1 || hosts[i]->busy()) return false;
        return true;
    }, [](bool ready) { return ready; });

    // Each panel now costs 4 ms per renderer request (3 requests = 12 ms per panel).
    for (int i = 0; i < 4; ++i) {
        scenes[i].step_ms = 4;
        scenes[i].reset_counts();
        inputs[i].states["turn"] = 10 + i;
    }

    // One display frame shares 16 ms across all 4 panels:
    // Panel 0 uses 12 ms (publishes), Panel 1 uses the remaining 4 ms (1 request, pauses),
    // Panels 2 and 3 get 0 ms wait budget (no wait loop stall).
    UiLiveFrameBudget remaining;
    const auto frame1 = draw_all(16.0, &remaining);
    CHECK(frame1[0].published);
    CHECK(scenes[0].requests == 3);
    CHECK_FALSE(frame1[1].published);
    CHECK(scenes[1].requests == 1);
    CHECK_FALSE(frame1[2].published);
    CHECK_FALSE(frame1[3].published);
    CHECK(scenes[2].requests <= 1);
    CHECK(scenes[3].requests <= 1);
    CHECK(remaining.remaining_ms == doctest::Approx(0.0));

    // Subsequent display frames carry fresh 16 ms budgets and finish panels 1..3 cleanly.
    std::array<int, 4> echoes = {-1, -1, -1, -1};
    read_state_int(frame1[0], "echo", &echoes[0]);
    draw_until([&] {
        const auto outs = draw_all(16.0);
        for (int i = 1; i < 4; ++i) {
            if (outs[i].published && echoes[i] < 0) read_state_int(outs[i], "echo", &echoes[i]);
        }
        return echoes[1] >= 0 && echoes[2] >= 0 && echoes[3] >= 0;
    }, [](bool ready) { return ready; });

    for (int i = 0; i < 4; ++i) {
        CHECK(echoes[i] == 10 + i);
        CHECK(scenes[i].aborts == 0);
    }
}

TEST_CASE("ui_piece: automatic per-frame display budget caps direct live panels without explicit budget") {
    using namespace caliper_ui;
    ScopedUiClock clock(0);
    BudgetSurface surface;
    std::array<ClockScene, 4> scenes;
    std::array<std::unique_ptr<UiPanelHost>, 4> hosts;
    std::array<UiFrameInput, 4> inputs;
    std::array<ImRect, 4> rects = {
        ImRect({10, 10}, {300, 220}),
        ImRect({320, 10}, {610, 220}),
        ImRect({10, 240}, {300, 460}),
        ImRect({320, 240}, {610, 460}),
    };
    UiFrameLimits limits;
    limits.quality_frame_ms = limits::kQualityFrameMs;
    for (int i = 0; i < 4; ++i) {
        scenes[i].clock = &clock;
        scenes[i].step_ms = 0;
        hosts[i] = std::make_unique<UiPanelHost>(UiPanelHost::Mode::Live);
        hosts[i]->set_scene_provider(&scenes[i]);
        const std::string id = "auto_p" + std::to_string(i);
        hosts[i]->set_piece(id, id, kFiveRequestScenePiece, limits);
        inputs[i].panel_id = id;
        inputs[i].states = {{"turn", 0}};
    }

    auto draw_all_direct = [&]() {
        std::array<UiPanelDrawOutput, 4> outs;
        surface.begin();
        for (int i = 0; i < 4; ++i) {
            ++inputs[i].frame;
            outs[i] = hosts[i]->draw(rects[i].Min, rects[i].Max, inputs[i], {});
            REQUIRE_MESSAGE(outs[i].error.ok(), outs[i].error.message);
        }
        surface.end();
        return outs;
    };

    draw_until([&] {
        draw_all_direct();
        for (int i = 0; i < 4; ++i)
            if (hosts[i]->frames_drawn() < 1 || hosts[i]->busy()) return false;
        return true;
    }, [](bool ready) { return ready; });

    // Each panel costs 6 ms per request (5 requests = 30 ms > 16 ms budget).
    for (int i = 0; i < 4; ++i) {
        scenes[i].step_ms = 6;
        scenes[i].reset_counts();
        inputs[i].states["turn"] = 20 + i;
    }

    // Without passing UiLiveFrameBudget*, Panel 0 consumes the frame's 16 ms budget (3 requests = 18 ms),
    // and Panels 1..3 get 0 ms wait budget on that same ImGui frame.
    const auto frame1 = draw_all_direct();
    CHECK_FALSE(frame1[0].published);
    CHECK(scenes[0].requests == 3);
    for (int i = 1; i < 4; ++i) {
        CHECK_FALSE(frame1[i].published);
        CHECK(scenes[i].requests <= 1);
    }

    std::array<int, 4> echoes = {-1, -1, -1, -1};
    draw_until([&] {
        const auto outs = draw_all_direct();
        for (int i = 0; i < 4; ++i) {
            if (outs[i].published && echoes[i] < 0) read_state_int(outs[i], "echo", &echoes[i]);
        }
        return echoes[0] >= 0 && echoes[1] >= 0 && echoes[2] >= 0 && echoes[3] >= 0;
    }, [](bool ready) { return ready; });
    for (int i = 0; i < 4; ++i) CHECK(echoes[i] == 20 + i);
}

TEST_CASE("ui_piece: kick_live runs multiple live panels concurrently so fast siblings publish on the same frame") {
    using namespace caliper_ui;
    ScopedUiClock clock(0);
    BudgetSurface surface;
    ClockScene slow_scene;
    slow_scene.clock = &clock;
    slow_scene.step_ms = 0;

    std::array<std::unique_ptr<UiPanelHost>, 4> hosts;
    std::array<UiFrameInput, 4> inputs;
    std::array<ImRect, 4> rects = {
        ImRect({10, 10}, {300, 220}),
        ImRect({320, 10}, {610, 220}),
        ImRect({10, 240}, {300, 460}),
        ImRect({320, 240}, {610, 460}),
    };
    const char* fast_src = R"luau(
return { draw = function(_ctx: UiContext)
    ui.text("Fast sibling")
    state.set("echo", state.get("turn"))
end }
)luau";

    UiFrameLimits limits;
    limits.quality_frame_ms = limits::kQualityFrameMs;
    hosts[0] = std::make_unique<UiPanelHost>(UiPanelHost::Mode::Live);
    hosts[0]->set_scene_provider(&slow_scene);
    hosts[0]->set_piece("kick_slow", "kick_slow", kThreeRequestScenePiece, limits);
    inputs[0].panel_id = "kick_slow";
    inputs[0].states = {{"turn", 0}};
    for (int i = 1; i < 4; ++i) {
        hosts[i] = std::make_unique<UiPanelHost>(UiPanelHost::Mode::Live);
        const std::string id = "kick_fast_" + std::to_string(i);
        hosts[i]->set_piece(id, id, fast_src, limits);
        inputs[i].panel_id = id;
        inputs[i].states = {{"turn", 0}};
    }

    auto draw_kicked = [&](double frame_budget_ms, UiLiveFrameBudget* out_budget = nullptr) {
        UiLiveFrameBudget budget{frame_budget_ms};
        std::array<UiPanelDrawOutput, 4> outs;
        surface.begin();
        for (int i = 0; i < 4; ++i) {
            ++inputs[i].frame;
            hosts[i]->kick_live(rects[i].Min, rects[i].Max, inputs[i], {});
        }
        for (int i = 0; i < 4; ++i) {
            outs[i] = hosts[i]->draw(rects[i].Min, rects[i].Max, inputs[i], {}, false, &budget);
            REQUIRE_MESSAGE(outs[i].error.ok(), outs[i].error.message);
        }
        surface.end();
        if (out_budget) *out_budget = budget;
        return outs;
    };

    // Warm up all four panels to frame 2 so font atlas glyphs are uploaded and workers are Idle.
    draw_until([&] {
        draw_kicked(1000.0);
        for (int i = 0; i < 4; ++i)
            if (hosts[i]->frames_drawn() < 2 || hosts[i]->busy()) return false;
        return true;
    }, [](bool ready) { return ready; });

    // Panel 0's first renderer request burns the entire 16 ms shared display budget.
    // While Panel 0 serves that request, wait for the already-kicked fast siblings to complete
    // on their worker threads, proving concurrent execution before Panel 0 finishes draw().
    slow_scene.step_ms = 16;
    slow_scene.reset_counts();
    bool siblings_finished_during_panel0 = false;
    slow_scene.on_begin = [&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            if (!hosts[1]->busy() && !hosts[2]->busy() && !hosts[3]->busy()) {
                siblings_finished_during_panel0 = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    };
    for (int i = 0; i < 4; ++i) inputs[i].states["turn"] = 30 + i;

    UiLiveFrameBudget remaining;
    const auto outs = draw_kicked(16.0, &remaining);
    CHECK(siblings_finished_during_panel0);
    CHECK_FALSE(outs[0].published);
    CHECK(remaining.remaining_ms == doctest::Approx(0.0));
    // All three fast siblings publish on the exact same display frame even with 0 ms budget left.
    for (int i = 1; i < 4; ++i) {
        CHECK(outs[i].published);
        int echo = -1;
        CHECK(read_state_int(outs[i], "echo", &echo));
        CHECK(echo == 30 + i);
    }

    // Panel 0 completes cleanly on subsequent frames.
    slow_scene.on_begin = nullptr;
    slow_scene.step_ms = 0;
    int slow_echo = -1;
    draw_until([&] {
        const auto next = draw_kicked(16.0);
        if (next[0].published) read_state_int(next[0], "echo", &slow_echo);
        return slow_echo >= 0;
    }, [](bool ready) { return ready; });
    CHECK(slow_echo == 30);
    CHECK(slow_scene.aborts == 0);
}

TEST_CASE("ui_piece: mid-draw budget expiry across multiple renderer requests completes without corruption") {
    using namespace caliper_ui;
    ScopedUiClock clock(0);
    BudgetSurface surface;
    ClockScene scene;
    scene.clock = &clock;
    scene.step_ms = 0;

    UiPanelHost host{UiPanelHost::Mode::Live};
    host.set_scene_provider(&scene);
    UiFrameLimits limits;
    limits.quality_frame_ms = limits::kQualityFrameMs;
    host.set_piece("mid_expiry", "mid_expiry", kFiveRequestScenePiece, limits);

    UiFrameInput input;
    input.panel_id = "mid_expiry";
    input.states = {{"turn", 0}};

    auto draw_one = [&](double frame_budget_ms, UiLiveFrameBudget* out_budget = nullptr) {
        UiLiveFrameBudget budget{frame_budget_ms};
        surface.begin();
        ++input.frame;
        auto out = host.draw({10, 10}, {300, 220}, input, {}, false, &budget);
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        if (out_budget) *out_budget = budget;
        return out;
    };

    draw_until([&] { return draw_one(1000.0); }, [](const auto& out) { return out.published; });

    scene.reset_counts();
    scene.step_ms = 6;
    input.states["turn"] = 7;

    // Frame 1: shared display budget is 10 ms. Request 1 (+6 ms) and Request 2 (+6 ms = 12 ms >= 10 ms)
    // expire mid-draw between lines1 and points, leaving wait_left_ = 4 ms on the panel.
    UiLiveFrameBudget b1;
    const auto f1 = draw_one(10.0, &b1);
    CHECK_FALSE(f1.published);
    CHECK(b1.remaining_ms == doctest::Approx(0.0));
    CHECK(scene.requests == 2);
    CHECK(scene.aborts == 0);
    CHECK(scene.mask_begins == 1);
    CHECK(scene.mask_commits == 0);
    CHECK(scene.mask_aborts == 0);

    // Frame 2: fresh 16 ms display budget, panel has 4 ms wait_left_ remaining.
    // Request 3 (+6 ms >= 4 ms) exhausts wait_left_, still mid-draw.
    const auto f2 = draw_one(16.0);
    CHECK_FALSE(f2.published);
    CHECK(scene.requests == 3);
    CHECK(scene.aborts == 0);

    // Remaining frames serve Requests 4 and 5 (one per frame) and publish cleanly with masks committed.
    const auto published = draw_until([&] { return draw_one(16.0); }, [](const auto& out) { return out.published; });
    CHECK(scene.requests == 5);
    CHECK(scene.log == std::vector<std::string>{"begin", "lines1", "points", "lines2", "finish"});
    CHECK(scene.aborts == 0);
    CHECK(scene.mask_begins == 1);
    CHECK(scene.mask_commits == 1);
    CHECK(scene.mask_aborts == 0);
    int echo = -1;
    CHECK(read_state_int(published, "echo", &echo));
    CHECK(echo == 7);
}

TEST_CASE("ui_piece: same-frame refused live draw preserves input router batches without double consumption") {
    using namespace caliper_ui;
    BudgetSurface surface;
    UiPanelHost host{UiPanelHost::Mode::Live};
    UiFrameLimits limits;
    // Generous budget so submit(true) finishes within the same display frame even under sanitizers.
    limits.quality_frame_ms = 10000.0;
    host.set_piece("refused_input", "refused_input", R"luau(
local clicks = 0
local draws = 0
return { draw = function(_ctx: UiContext)
    draws += 1
    if ui.button("Ping") then
        clicks += 1
    end
    state.set("clicks", clicks)
    state.set("draws", draws)
    if state.get("refuse_on_draw") == draws then
        ui.scan_progress(1, 2)
    end
end }
)luau", limits);

    UiFrameInput input;
    input.panel_id = "refused_input";
    input.states = {{"refuse_on_draw", 0}};

    auto draw_at = [&](ImVec2 pointer, bool down) {
        surface.begin(pointer, down);
        ++input.frame;
        auto out = host.draw({12, 12}, {300, 220}, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        return out;
    };

    const auto first = draw_until([&] { return draw_at({2, 2}, false); },
                                  [](const auto& out) { return out.published; });
    ImVec2 button_center{50.0f, 30.0f};
    bool found_button = false;
    for (const auto& w : first.widgets) {
        if (w.kind == "button" && w.label == "Ping") {
            button_center = {w.rect[0] + w.rect[2] * 0.5f, w.rect[1] + w.rect[3] * 0.5f};
            found_button = true;
            break;
        }
    }
    REQUIRE(found_button);

    int initial_draws = 0;
    REQUIRE(read_state_int(first, "draws", &initial_draws));

    // Press the button and publish that frame cleanly.
    const auto pressed = draw_until([&] { return draw_at(button_center, true); },
                                    [](const auto& out) { return out.published; });
    int press_draws = 0;
    REQUIRE(read_state_int(pressed, "draws", &press_draws));

    // Release on the next draw and refuse that exact draw via scan_progress so UiLivePanel::draw
    // triggers submit(false) at the end of the SAME display frame.
    input.states["refuse_on_draw"] = press_draws + 1;
    const auto refused = draw_at(button_center, false);
    CHECK_FALSE(refused.published);
    CHECK(refused.held_mark);

    // Collect the follow-up draw started by submit(false): the single click must register exactly once.
    input.states["refuse_on_draw"] = 0;
    const auto after_refusal = draw_until([&] { return draw_at(button_center, false); },
                                          [](const auto& out) { return out.published; });
    int clicks = -1;
    REQUIRE(read_state_int(after_refusal, "clicks", &clicks));
    CHECK(clicks == 1);

    // A subsequent press + release must still be delivered without dropped events.
    draw_until([&] { return draw_at(button_center, true); }, [](const auto& out) { return out.published; });
    const auto second_click = draw_until([&] { return draw_at(button_center, false); },
                                         [](const auto& out) { return out.published; });
    REQUIRE(read_state_int(second_click, "clicks", &clicks));
    CHECK(clicks == 2);
}
