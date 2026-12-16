#include <doctest/doctest.h>

#include "test_clock.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_piece_input.h"

#include <imgui_internal.h>
#include <implot.h>
#include <implot3d.h>

#include <array>
#include <cfloat>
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

// Draws until `ready` holds. A wait that does not end gets the long test notice.
template <class Draw, class Ready>
auto draw_until(const Draw& draw, const Ready& ready) {
    auto out = draw();
    while (!ready(out)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));   // a poll slice between frames
        out = draw();
    }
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

bool is_live_idle(const caliper_ui::UiPanelHost& host) {
    return !host.busy() && !host.has_ready_live_frame();
}

struct ClockScene final : caliper_ui::UiSceneProvider {
    ScopedLiveWaitClock* wait_clock = nullptr;
    int step_ms = 0;
    int sleep_ms = 0;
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
        if (sleep_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        if (wait_clock && step_ms > 0) wait_clock->advance(step_ms);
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
    ScopedLiveWaitClock wait_clock;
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
        scenes[i].wait_clock = &wait_clock;
        scenes[i].step_ms = 0;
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
            if (hosts[i]->frames_drawn() < 1 || !is_live_idle(*hosts[i])) return false;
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
    ScopedLiveWaitClock wait_clock;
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
        scenes[i].wait_clock = &wait_clock;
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
            if (hosts[i]->frames_drawn() < 1 || !is_live_idle(*hosts[i])) return false;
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
    ScopedLiveWaitClock wait_clock;
    BudgetSurface surface;
    ClockScene slow_scene;
    slow_scene.wait_clock = &wait_clock;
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

    auto draw_kicked = [&](double frame_budget_ms, UiLiveFrameBudget* out_budget = nullptr,
                           std::array<bool, 4>* out_kicked = nullptr) {
        UiLiveFrameBudget budget{frame_budget_ms};
        std::array<UiPanelDrawOutput, 4> outs;
        surface.begin();
        for (int i = 0; i < 4; ++i) {
            ++inputs[i].frame;
            const bool k = hosts[i]->kick_live(rects[i].Min, rects[i].Max, inputs[i], {});
            if (out_kicked) (*out_kicked)[i] = k;
        }
        for (int i = 0; i < 4; ++i) {
            outs[i] = hosts[i]->draw(rects[i].Min, rects[i].Max, inputs[i], {}, false, &budget);
            REQUIRE_MESSAGE(outs[i].error.ok(), outs[i].error.message);
        }
        surface.end();
        if (out_budget) *out_budget = budget;
        return outs;
    };

    // Warm up all four panels to frame 2 so observe() has run, font glyphs are uploaded,
    // and all workers are Idle.
    draw_until([&] {
        draw_kicked(1000.0);
        for (int i = 0; i < 4; ++i)
            if (hosts[i]->frames_drawn() < 2 || !is_live_idle(*hosts[i])) return false;
        return true;
    }, [](bool ready) { return ready; });

    // Panel 0's first renderer request burns the entire 16 ms shared display budget.
    // While Panel 0 serves that request, wait for the already-kicked fast siblings to complete
    // on their worker threads, proving concurrent execution before Panel 0 finishes draw().
    slow_scene.step_ms = 16;
    slow_scene.reset_counts();
    bool siblings_finished_during_panel0 = false;
    slow_scene.on_begin = [&] {
        for (int i = 1; i <= 3; ++i) {
            // A sibling that is not busy and has no ready frame was not kicked or failed: its frame
            // can no longer come, and the later checks report it.
            while (!hosts[i]->has_ready_live_frame()) {
                if (!hosts[i]->busy() && !hosts[i]->has_ready_live_frame()) return;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));   // a poll slice
            }
        }
        siblings_finished_during_panel0 = true;
    };
    for (int i = 0; i < 4; ++i) inputs[i].states["turn"] = 30 + i;

    UiLiveFrameBudget remaining;
    std::array<bool, 4> kicked = {false, false, false, false};
    const auto outs = draw_kicked(16.0, &remaining, &kicked);
    for (int i = 0; i < 4; ++i) CHECK(kicked[i]);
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
    ScopedLiveWaitClock wait_clock;
    BudgetSurface surface;
    ClockScene scene;
    scene.wait_clock = &wait_clock;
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

    draw_until([&] { return draw_one(1000.0); },
               [&](const auto& out) { return out.published && is_live_idle(host); });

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
                                  [&](const auto& out) { return out.published && is_live_idle(host); });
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
                                    [&](const auto& out) { return out.published && is_live_idle(host); });
    int press_draws = 0;
    REQUIRE(read_state_int(pressed, "draws", &press_draws));

    // Release on the next draw and refuse that exact draw via scan_progress so UiLivePanel::draw
    // triggers submit(false) at the end of the SAME display frame.
    input.states["refuse_on_draw"] = press_draws + 1;
    const auto refused = draw_at(button_center, false);
    CHECK_FALSE(refused.published);
    CHECK(refused.held_mark);

    // Collect the follow-up draw started by submit(false) without mutating read state mid-scan:
    // draws is now press_draws + 2, so the scan completes and the single click registers once.
    const auto after_refusal = draw_until([&] { return draw_at(button_center, false); },
                                          [&](const auto& out) { return out.published && is_live_idle(host); });
    int clicks = -1;
    REQUIRE(read_state_int(after_refusal, "clicks", &clicks));
    CHECK(clicks == 1);
    input.states["refuse_on_draw"] = 0;

    // A subsequent press + release must still be delivered without dropped events.
    draw_until([&] { return draw_at(button_center, true); },
               [&](const auto& out) { return out.published && is_live_idle(host); });
    const auto second_click = draw_until([&] { return draw_at(button_center, false); },
                                         [&](const auto& out) { return out.published && is_live_idle(host); });
    REQUIRE(read_state_int(second_click, "clicks", &clicks));
    CHECK(clicks == 2);
}

TEST_CASE("ui_piece: ScopedUiClock does not interfere with UiLivePanel wait budgets") {
    using namespace caliper_ui;
    REQUIRE(UiLiveWaitClock::current() == nullptr);
    BudgetSurface surface;
    ClockScene scene;
    UiPanelHost host{UiPanelHost::Mode::Live};
    host.set_scene_provider(&scene);
    UiFrameLimits limits;
    limits.quality_frame_ms = 500.0;
    host.set_piece("clock_isolation", "clock_isolation", kThreeRequestScenePiece, limits);

    UiFrameInput input;
    input.panel_id = "clock_isolation";
    input.states = {{"turn", 0}};

    auto draw_once = [&](double frame_budget_ms, UiLiveFrameBudget* out_budget = nullptr) {
        UiLiveFrameBudget budget{frame_budget_ms};
        surface.begin();
        ++input.frame;
        auto out = host.draw({10, 10}, {300, 220}, input, {}, false, &budget);
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        if (out_budget) *out_budget = budget;
        return out;
    };

    draw_until([&] { return draw_once(500.0); },
               [&](const auto& out) { return out.published && is_live_idle(host); });

    // Constant ScopedUiClock(0) must still charge real monotonic wait time.
    {
        ScopedUiClock zero_clock(0);
        scene.reset_counts();
        scene.sleep_ms = 3;
        input.states["turn"] = 1;
        UiLiveFrameBudget budget;
        const auto out = draw_once(500.0, &budget);
        CHECK(out.published);
        CHECK(scene.requests == 3);
        CHECK(budget.remaining_ms < 495.0);
    }

    // Stepped ScopedUiClock(600) larger than the 500 ms budget must not burn virtual ticks
    // before await_request or skip waiting on the live panel.
    {
        ScopedUiClock stepped_clock(600);
        scene.reset_counts();
        scene.sleep_ms = 0;
        input.states["turn"] = 2;
        UiLiveFrameBudget budget;
        const auto out = draw_once(500.0, &budget);
        CHECK(out.published);
        CHECK(scene.requests == 3);
        CHECK(budget.remaining_ms > 0.0);
    }
}

TEST_CASE("ui_piece: claimed wheel input defers kick_live and preserves wheel routing") {
    using namespace caliper_ui;
    ScopedLiveWaitClock wait_clock;
    BudgetSurface surface;
    UiPanelHost host{UiPanelHost::Mode::Live};
    UiFrameLimits limits;
    limits.quality_frame_ms = limits::kQualityFrameMs;
    host.set_piece("wheel_kick", "wheel_kick", R"luau(
return { draw = function(_ctx: UiContext)
    ui.scroll("WheelScroll", 220, 80, function()
        ui.button("Marker", 120, 24)
        for i = 1, 24 do
            ui.text("Row " .. tostring(i))
        end
    end)
end }
)luau", limits);

    UiFrameInput input;
    input.panel_id = "wheel_kick";
    const ImRect rect({10, 10}, {300, 220});

    auto marker_y = [](const UiPanelDrawOutput& out, float* y) {
        for (const auto& w : out.widgets) {
            if (w.kind == "button" && w.label == "Marker") {
                *y = w.rect[1];
                return true;
            }
        }
        return false;
    };

    const ImVec2 scroll_pos{80.0f, 60.0f};
    const auto warmed = draw_until([&] {
        surface.begin(scroll_pos, false);
        ++input.frame;
        auto out = host.draw(rect.Min, rect.Max, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        return out;
    }, [&](const auto& out) { return out.published && out.frames >= 2 && is_live_idle(host); });

    float y_before = 0.0f;
    REQUIRE(marker_y(warmed, &y_before));

    // On an idle steady frame with stationary pointer, kick_live succeeds.
    {
        surface.begin();
        ++input.frame;
        CHECK(host.kick_live(rect.Min, rect.Max, input, {}));
        auto out = host.draw(rect.Min, rect.Max, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        CHECK(out.published);
    }

    // Queue a wheel delta before NewFrame(): Host::new_frame claims the wheel axis and zeroes
    // io.MouseWheel, yet wheel_owner, has_pending_input, and kick_live must still detect it.
    ImGui::GetIO().AddMouseWheelEvent(0.0f, -3.0f);
    surface.begin();
    auto& ctx = *ImGui::GetCurrentContext();
    CHECK(ctx.IO.MouseWheel == 0.0f);
    CHECK(UiPieceInput::wheel_owner(ctx) == &host.piece_input());
    CHECK(UiPieceInput::has_pending_input(ctx));
    CHECK_FALSE(host.kick_live(rect.Min, rect.Max, input, {}));
    ++input.frame;
    const auto scrolled = host.draw(rect.Min, rect.Max, input, {});
    surface.end();
    REQUIRE_MESSAGE(scrolled.error.ok(), scrolled.error.message);
    CHECK(scrolled.published);

    // Draw one follow-up frame to observe the scrolled button layout.
    surface.begin();
    ++input.frame;
    const auto after_scroll = host.draw(rect.Min, rect.Max, input, {});
    surface.end();
    REQUIRE_MESSAGE(after_scroll.error.ok(), after_scroll.error.message);
    CHECK(after_scroll.published);
    float y_after = 0.0f;
    REQUIRE(marker_y(after_scroll, &y_after));
    CHECK(y_after < y_before);
}

TEST_CASE("ui_piece: keyboard navigation activation and non-character keys defer kick_live") {
    using namespace caliper_ui;
    ScopedLiveWaitClock wait_clock;
    BudgetSurface surface;
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    UiPanelHost host{UiPanelHost::Mode::Live};
    UiFrameLimits limits;
    limits.quality_frame_ms = limits::kQualityFrameMs;
    host.set_piece("nav_kick", "nav_kick", R"luau(
local clicks = 0
return { draw = function(_ctx: UiContext)
    if ui.button("Trigger", 120, 30) then
        clicks += 1
    end
    state.set("clicks", clicks)
end }
)luau", limits);

    UiFrameInput input;
    input.panel_id = "nav_kick";
    const ImRect rect({12, 50}, {320, 210});
    ImGuiID before_id = 0;
    ImGuiID body_id = 0;

    auto draw_frame = [&](bool focus_before = false, bool try_kick = false, bool* kicked_out = nullptr,
                          const std::function<void(ImGuiContext&)>& before_kick = nullptr) {
        surface.begin();
        auto& ctx = *ImGui::GetCurrentContext();
        if (focus_before) ImGui::SetKeyboardFocusHere();
        ImGui::Button("Before");
        before_id = ImGui::GetItemID();
        if (before_kick) before_kick(ctx);
        ++input.frame;
        if (try_kick) {
            const bool k = host.kick_live(rect.Min, rect.Max, input, {});
            if (kicked_out) *kicked_out = k;
        }
        auto out = host.draw(rect.Min, rect.Max, input, {});
        body_id = ImGui::GetItemID();
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        return out;
    };

    draw_until([&] { return draw_frame(true); },
               [&](const auto& out) { return out.published && out.frames >= 2 && is_live_idle(host); });
    draw_frame();
    REQUIRE(ImGui::GetCurrentContext()->NavId == before_id);

    // Steady idle frame allows kick_live.
    bool idle_kicked = false;
    draw_frame(false, true, &idle_kicked);
    CHECK(idle_kicked);

    // Tab onto the piece placeholder body.
    ImGui::SetNavCursorVisible(true);
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Tab, true);
    draw_frame();
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Tab, false);
    draw_frame();
    REQUIRE(ImGui::GetCurrentContext()->NavId == body_id);

    // Enter activates host navigation into the piece body (NavActivateId == body_id):
    // kick_live must return false so observe() runs enter_navigation() before begin().
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, true);
    bool nav_kicked = true;
    draw_frame(false, true, &nav_kicked, [&](ImGuiContext& ctx) {
        CHECK(ctx.NavActivateId == body_id);
        CHECK(UiPieceInput::has_pending_input(ctx));
    });
    CHECK_FALSE(nav_kicked);
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, false);
    draw_frame();
    REQUIRE(ImGui::GetCurrentContext()->NavWindow != nullptr);
    CHECK(ImGui::GetCurrentContext()->NavWindow->ChildId == body_id);
    CHECK(UiPieceInput::keyboard_owner(*ImGui::GetCurrentContext()) == &host.piece_input());

    // Press non-character key Space while focused on the Trigger button (not text input):
    // InputQueueCharacters is empty and keyboard_captured is false, yet kick_live must defer
    // and the button activation must not be dropped.
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Space, true);
    bool key_kicked = true;
    const auto pressed = draw_frame(false, true, &key_kicked, [&](ImGuiContext& ctx) {
        CHECK(ctx.IO.InputQueueCharacters.empty());
        CHECK_FALSE(UiPieceInput::keyboard_captured(ctx));
        CHECK(UiPieceInput::keyboard_owner(ctx) == &host.piece_input());
        CHECK(UiPieceInput::has_pending_input(ctx));
    });
    CHECK_FALSE(key_kicked);
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Space, false);
    const auto released = draw_frame();

    int clicks = 0;
    if (!read_state_int(released, "clicks", &clicks)) read_state_int(pressed, "clicks", &clicks);
    CHECK(clicks == 1);

    // Next idle frame resumes kick_live cleanly.
    bool resumed_kicked = false;
    draw_frame(false, true, &resumed_kicked);
    CHECK(resumed_kicked);
}

TEST_CASE("ui_piece: hidden-tab return and rect move defer kick_live on transition frames") {
    using namespace caliper_ui;
    ScopedLiveWaitClock wait_clock;
    BudgetSurface surface;
    ClockScene scene;
    scene.wait_clock = &wait_clock;
    scene.step_ms = 0;

    float observed_private_dt = -1.0f;
    scene.on_begin = [&] { observed_private_dt = ImGui::GetIO().DeltaTime; };

    UiPanelHost host{UiPanelHost::Mode::Live};
    host.set_scene_provider(&scene);
    UiFrameLimits limits;
    limits.quality_frame_ms = limits::kQualityFrameMs;
    host.set_piece("transition_kick", "transition_kick", kThreeRequestScenePiece, limits);

    UiFrameInput input;
    input.panel_id = "transition_kick";
    input.states = {{"turn", 0}};

    const ImRect rect_a({10, 10}, {300, 220});
    const ImRect rect_b({48, 26}, {338, 236});
    const ImRect rect_c({48, 26}, {380, 260});

    // Frame 1 (never observed yet): kick_live must return false.
    {
        surface.begin();
        ++input.frame;
        CHECK_FALSE(host.kick_live(rect_a.Min, rect_a.Max, input, {}));
        auto out = host.draw(rect_a.Min, rect_a.Max, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
    }

    draw_until([&] {
        surface.begin();
        ++input.frame;
        auto out = host.draw(rect_a.Min, rect_a.Max, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        return out;
    }, [&](const auto& out) { return out.published && out.frames >= 2 && is_live_idle(host); });

    // Steady frame at rect_a: kick_live succeeds.
    {
        surface.begin();
        ++input.frame;
        CHECK(host.kick_live(rect_a.Min, rect_a.Max, input, {}));
        auto out = host.draw(rect_a.Min, rect_a.Max, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        CHECK(out.published);
    }

    // Moved rect_b: kick_live defers on transition frame, then resumes on steady frame.
    {
        surface.begin();
        ++input.frame;
        CHECK_FALSE(host.kick_live(rect_b.Min, rect_b.Max, input, {}));
        auto out = host.draw(rect_b.Min, rect_b.Max, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        CHECK(out.published);
    }
    {
        surface.begin();
        ++input.frame;
        CHECK(host.kick_live(rect_b.Min, rect_b.Max, input, {}));
        auto out = host.draw(rect_b.Min, rect_b.Max, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        CHECK(out.published);
    }

    // Resized rect_c (same origin, changed max): kick_live defers on transition frame, then resumes.
    {
        surface.begin();
        ++input.frame;
        CHECK_FALSE(host.kick_live(rect_c.Min, rect_c.Max, input, {}));
        auto out = host.draw(rect_c.Min, rect_c.Max, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        CHECK(out.published);
    }
    {
        surface.begin();
        ++input.frame;
        CHECK(host.kick_live(rect_c.Min, rect_c.Max, input, {}));
        auto out = host.draw(rect_c.Min, rect_c.Max, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        CHECK(out.published);
    }

    // Simulate hidden tab for 20 frames (0.333 s elapsed): end_frame calls release().
    for (int f = 0; f < 20; ++f) {
        surface.begin();
        surface.end();
    }

    // Return frame after hidden tab: kick_live must defer so observe() resets input_time
    // and private DeltaTime stays at one display frame (~1/60 s), not the 20-frame gap.
    observed_private_dt = -1.0f;
    {
        surface.begin();
        ++input.frame;
        CHECK_FALSE(host.kick_live(rect_c.Min, rect_c.Max, input, {}));
        auto out = host.draw(rect_c.Min, rect_c.Max, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        CHECK(out.published);
    }
    CHECK(observed_private_dt == doctest::Approx(1.0f / 60.0f).epsilon(0.01));

    // Following steady frame resumes kick_live.
    {
        surface.begin();
        ++input.frame;
        CHECK(host.kick_live(rect_c.Min, rect_c.Max, input, {}));
        auto out = host.draw(rect_c.Min, rect_c.Max, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        CHECK(out.published);
    }
}

TEST_CASE("ui_piece: per-context wait hook resets across context recreation, combines caps, and charges zero-budget poll") {
    using namespace caliper_ui;
    ScopedLiveWaitClock wait_clock;
    UiFrameLimits limits;
    limits.quality_frame_ms = limits::kQualityFrameMs;

    // Part A: Context destroy and recreate resets per-context frame wait tracking (no ABA).
    {
        ClockScene panel_scene;
        ClockScene burner_scene;
        panel_scene.wait_clock = &wait_clock;
        burner_scene.wait_clock = &wait_clock;

        UiPanelHost panel{UiPanelHost::Mode::Live};
        UiPanelHost burner{UiPanelHost::Mode::Live};
        panel.set_scene_provider(&panel_scene);
        burner.set_scene_provider(&burner_scene);
        panel.set_piece("aba_panel", "aba_panel", kThreeRequestScenePiece, limits);
        burner.set_piece("aba_burner", "aba_burner", kFiveRequestScenePiece, limits);
        UiFrameInput panel_in;
        panel_in.panel_id = "aba_panel";
        panel_in.states = {{"turn", 0}};
        UiFrameInput burner_in;
        burner_in.panel_id = "aba_burner";
        burner_in.states = {{"turn", 0}};

        // Warm up both workers so both are Idle before the Frame 1 ABA cycles.
        {
            BudgetSurface warmup;
            draw_until([&] {
                warmup.begin();
                ++panel_in.frame;
                ++burner_in.frame;
                auto r0 = panel.draw({10, 10}, {300, 220}, panel_in, {});
                auto r1 = burner.draw({320, 10}, {610, 220}, burner_in, {});
                warmup.end();
                REQUIRE_MESSAGE(r0.error.ok(), r0.error.message);
                REQUIRE_MESSAGE(r1.error.ok(), r1.error.message);
                return panel.frames_drawn() >= 1 && is_live_idle(panel) &&
                       burner.frames_drawn() >= 1 && is_live_idle(burner);
            }, [](bool ready) { return ready; });
        }

        for (int cycle = 0; cycle < 3; ++cycle) {
            // Context 1: FrameCount == 1 burns the full 16 ms context wait budget (3 x 6 ms = 18 ms),
            // then Context 1 is destroyed immediately.
            {
                BudgetSurface burned_ctx;
                burner_scene.reset_counts();
                burner_scene.step_ms = 6;
                burner_in.states["turn"] = cycle;
                burned_ctx.begin();
                REQUIRE(ImGui::GetFrameCount() == 1);
                ++burner_in.frame;
                const auto burned = burner.draw({320, 10}, {610, 220}, burner_in, {});
                burned_ctx.end();
                REQUIRE_MESSAGE(burned.error.ok(), burned.error.message);
                CHECK_FALSE(burned.published);
                CHECK(burner_scene.requests == 3);
            }
            // Context 2 (likely reusing Context 1's address) starts at FrameCount == 1 with a fresh
            // per-context wait hook and must publish 12 ms (3 x 4 ms) on Frame 1 without starvation.
            {
                BudgetSurface fresh_ctx;
                panel_scene.reset_counts();
                panel_scene.step_ms = 4;
                panel_in.states["turn"] = cycle + 1;
                fresh_ctx.begin();
                REQUIRE(ImGui::GetFrameCount() == 1);
                ++panel_in.frame;
                const auto fresh = panel.draw({10, 10}, {300, 220}, panel_in, {});
                fresh_ctx.end();
                REQUIRE_MESSAGE(fresh.error.ok(), fresh.error.message);
                CHECK(fresh.published);
                CHECK(panel_scene.requests == 3);
                // Drain burner cleanly before the next cycle.
                burner_scene.step_ms = 0;
                draw_until([&] {
                    fresh_ctx.begin();
                    ++burner_in.frame;
                    auto r = burner.draw({320, 10}, {610, 220}, burner_in, {});
                    fresh_ctx.end();
                    REQUIRE_MESSAGE(r.error.ok(), r.error.message);
                    return is_live_idle(burner);
                }, [](bool idle) { return idle; });
            }
        }
    }

    // Part B: Combined cap across direct UiPanelHost draw and a separate UiLiveFrameBudget in one frame.
    {
        BudgetSurface surface;
        std::array<ClockScene, 2> scenes;
        std::array<std::unique_ptr<UiPanelHost>, 2> hosts;
        std::array<UiFrameInput, 2> inputs;
        const std::array<ImRect, 2> rects = {
            ImRect({10, 10}, {300, 220}),
            ImRect({320, 10}, {610, 220}),
        };
        for (int i = 0; i < 2; ++i) {
            scenes[i].wait_clock = &wait_clock;
            scenes[i].step_ms = 0;
            hosts[i] = std::make_unique<UiPanelHost>(UiPanelHost::Mode::Live);
            hosts[i]->set_scene_provider(&scenes[i]);
            const std::string id = "split_cap_" + std::to_string(i);
            hosts[i]->set_piece(id, id, kFiveRequestScenePiece, limits);
            inputs[i].panel_id = id;
            inputs[i].states = {{"turn", 0}};
        }
        draw_until([&] {
            surface.begin();
            for (int i = 0; i < 2; ++i) {
                ++inputs[i].frame;
                auto r = hosts[i]->draw(rects[i].Min, rects[i].Max, inputs[i], {});
                REQUIRE_MESSAGE(r.error.ok(), r.error.message);
            }
            surface.end();
            return hosts[0]->frames_drawn() >= 1 && is_live_idle(*hosts[0]) &&
                   hosts[1]->frames_drawn() >= 1 && is_live_idle(*hosts[1]);
        }, [](bool ready) { return ready; });

        // Panel 0 draws without explicit display_budget and burns 18 ms (3 requests x 6 ms).
        // Panel 1 draws on the SAME ImGui frame with a fresh UiLiveFrameBudget{16.0},
        // which must still be capped by context_left_ms == 0.0.
        scenes[0].step_ms = 6;
        scenes[1].step_ms = 6;
        scenes[0].reset_counts();
        scenes[1].reset_counts();
        UiLiveFrameBudget fresh_budget{16.0};
        surface.begin();
        ++inputs[0].frame;
        const auto out0 = hosts[0]->draw(rects[0].Min, rects[0].Max, inputs[0], {});
        ++inputs[1].frame;
        const auto out1 = hosts[1]->draw(rects[1].Min, rects[1].Max, inputs[1], {}, false, &fresh_budget);
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
        CHECK_FALSE(out0.published);
        CHECK(scenes[0].requests == 3);
        CHECK_FALSE(out1.published);
        CHECK(scenes[1].requests <= 1);
    }

    // Part C: Zero-budget poll(renderer) time deducts from the shared display budget.
    {
        BudgetSurface surface;
        ClockScene slow_scene;
        ClockScene sibling_scene;
        slow_scene.wait_clock = &wait_clock;
        sibling_scene.wait_clock = &wait_clock;

        UiPanelHost slow{UiPanelHost::Mode::Live};
        UiPanelHost sibling{UiPanelHost::Mode::Live};
        slow.set_scene_provider(&slow_scene);
        sibling.set_scene_provider(&sibling_scene);
        slow.set_piece("zero_poll_slow", "zero_poll_slow", kFiveRequestScenePiece, limits);
        sibling.set_piece("zero_poll_sib", "zero_poll_sib", kThreeRequestScenePiece, limits);

        UiFrameInput slow_in;
        slow_in.panel_id = "zero_poll_slow";
        slow_in.states = {{"turn", 0}};
        UiFrameInput sib_in;
        sib_in.panel_id = "zero_poll_sib";
        sib_in.states = {{"turn", 0}};

        draw_until([&] {
            surface.begin();
            ++slow_in.frame;
            ++sib_in.frame;
            auto r0 = slow.draw({10, 10}, {300, 220}, slow_in, {});
            auto r1 = sibling.draw({320, 10}, {610, 220}, sib_in, {});
            surface.end();
            REQUIRE_MESSAGE(r0.error.ok(), r0.error.message);
            REQUIRE_MESSAGE(r1.error.ok(), r1.error.message);
            return slow.frames_drawn() >= 1 && is_live_idle(slow) &&
                   sibling.frames_drawn() >= 1 && is_live_idle(sibling);
        }, [](bool ready) { return ready; });

        // Frame 1: slow panel burns its full 16 ms wait_left_ on 2 requests (8 ms each), leaving wait_left_ == 0.
        slow_scene.step_ms = 8;
        slow_scene.reset_counts();
        {
            UiLiveFrameBudget b1{16.0};
            surface.begin();
            ++slow_in.frame;
            const auto out = slow.draw({10, 10}, {300, 220}, slow_in, {}, false, &b1);
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            CHECK_FALSE(out.published);
            CHECK(slow_scene.requests == 2);
            CHECK(b1.remaining_ms == doctest::Approx(0.0));
        }

        // Wait briefly so slow worker posts Request 3 ("points") before Frame 2's zero-budget poll.
        // We draw Frame 2 once Request 3 is served (if worker hasn't posted yet, keep polling with fresh budget).
        sibling_scene.step_ms = 4;
        sibling_scene.reset_counts();
        bool charged_zero_budget_poll = false;
        while (!charged_zero_budget_poll) {
            const int prev_reqs = slow_scene.requests;
            UiLiveFrameBudget b2{16.0};
            surface.begin();
            ++slow_in.frame;
            const auto out0 = slow.draw({10, 10}, {300, 220}, slow_in, {}, false, &b2);
            REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
            if (slow_scene.requests > prev_reqs) {
                // Slow panel had wait_left_ == 0 (budget == 0), yet poll(renderer) spent 8 ms.
                CHECK(b2.remaining_ms == doctest::Approx(8.0));
                ++sib_in.frame;
                const auto out1 = sibling.draw({320, 10}, {610, 220}, sib_in, {}, false, &b2);
                REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
                // Sibling only got the remaining 8 ms (2 requests x 4 ms), so it pauses instead of publishing.
                CHECK_FALSE(out1.published);
                CHECK(sibling_scene.requests == 2);
                CHECK(b2.remaining_ms == doctest::Approx(0.0));
                charged_zero_budget_poll = true;
            }
            surface.end();
            if (!charged_zero_budget_poll) std::this_thread::sleep_for(std::chrono::milliseconds(1));   // a poll slice
        }
    }
}

TEST_CASE("ui_piece: collapsed host window skips kick_live with zero leaked GPU masks") {
    using namespace caliper_ui;
    ScopedLiveWaitClock wait_clock;
    BudgetSurface surface;
    ClockScene scene;
    scene.wait_clock = &wait_clock;
    scene.step_ms = 0;

    UiPanelHost host{UiPanelHost::Mode::Live};
    host.set_scene_provider(&scene);
    UiFrameLimits limits;
    limits.quality_frame_ms = limits::kQualityFrameMs;
    host.set_piece("collapsed_panel", "collapsed_panel", kThreeRequestScenePiece, limits);

    UiFrameInput input;
    input.panel_id = "collapsed_panel";
    input.states = {{"turn", 0}};
    const ImRect rect({20, 40}, {300, 220});

    auto draw_in_collapsible = [&](bool collapsed, bool try_kick, bool* kicked_out = nullptr) {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({10, 10}, ImGuiCond_Always);
        ImGui::SetNextWindowSize({400, 300}, ImGuiCond_Always);
        ImGui::SetNextWindowCollapsed(collapsed, ImGuiCond_Always);
        const bool visible = ImGui::Begin("##collapsible_live_host", nullptr, ImGuiWindowFlags_NoSavedSettings);
        ImGuiWindow* win = ImGui::GetCurrentWindow();
        if (collapsed) {
            CHECK_FALSE(visible);
            CHECK(win->SkipItems);
            CHECK_FALSE(win->Hidden);
        }
        UiPanelDrawOutput out;
        ++input.frame;
        if (try_kick) {
            const bool k = host.kick_live(rect.Min, rect.Max, input, {});
            if (kicked_out) *kicked_out = k;
        }
        if (visible) {
            out = host.draw(rect.Min, rect.Max, input, {});
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        }
        ImGui::End();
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
        return out;
    };

    // Warm up while expanded.
    draw_until([&] { return draw_in_collapsible(false, false); },
               [&](const auto& out) { return out.published && out.frames >= 2 && is_live_idle(host); });

    // Expanded steady frame kicks normally with balanced masks.
    scene.reset_counts();
    bool expanded_kicked = false;
    const auto expanded_out = draw_in_collapsible(false, true, &expanded_kicked);
    CHECK(expanded_kicked);
    CHECK(expanded_out.published);
    CHECK(scene.mask_begins == 1);
    CHECK(scene.mask_commits == 1);
    CHECK(scene.mask_aborts == 0);

    // Collapsed frame: SkipItems == true while Hidden == false. kick_live must return false
    // without starting the worker or opening a GPU key-mask frame.
    scene.reset_counts();
    bool collapsed_kicked = true;
    draw_in_collapsible(true, true, &collapsed_kicked);
    CHECK_FALSE(collapsed_kicked);
    CHECK_FALSE(host.busy());
    CHECK(scene.mask_begins == 0);
    CHECK(scene.mask_commits == 0);
    CHECK(scene.mask_aborts == 0);

    // Expanding again resumes cleanly without stale masks.
    const auto reopened = draw_in_collapsible(false, true, &expanded_kicked);
    CHECK_FALSE(expanded_kicked);  // Transition frame after release() defers kick_live (F3).
    CHECK(reopened.published);
    CHECK(scene.mask_begins == 1);
    CHECK(scene.mask_commits == 1);
    CHECK(scene.mask_aborts == 0);
}

TEST_CASE("ui_piece: idle focused input_text reports no pending input and allows parallel kick_live") {
    using namespace caliper_ui;
    ScopedLiveWaitClock wait_clock;
    BudgetSurface surface;
    UiFrameLimits limits;
    limits.quality_frame_ms = limits::kQualityFrameMs;

    UiPanelHost p0{UiPanelHost::Mode::Live};
    UiPanelHost p1{UiPanelHost::Mode::Live};
    p0.set_piece("idle_text_p0", "idle_text_p0", R"luau(
return { draw = function(_ctx: UiContext)
    local value = state.get("note")
    local text, changed = ui.input_text("Note", if type(value) == "string" then value else "")
    if changed then
        state.set("note", text)
    end
    ui.text("0123456789 x")
end }
)luau", limits);
    p1.set_piece("idle_text_p1", "idle_text_p1", R"luau(
return { draw = function(ctx: UiContext)
    ui.text("sibling 0123456789 " .. tostring(ctx.frame))
end }
)luau", limits);

    UiFrameInput in0;
    in0.panel_id = "idle_text_p0";
    in0.states = {{"note", ""}};
    UiFrameInput in1;
    in1.panel_id = "idle_text_p1";

    const ImRect rect0({12, 12}, {300, 200});
    const ImRect rect1({320, 12}, {620, 200});

    auto read_note = [](const UiPanelDrawOutput& out, std::string* value) {
        for (const auto& write : out.state_writes) {
            if (write.id == "note" && write.value.is_string()) {
                *value = write.value.get<std::string>();
                return true;
            }
        }
        return false;
    };

    auto draw_pair = [&](ImVec2 pointer = {-1.0f, -1.0f}, bool down = false) {
        surface.begin(pointer, down);
        ++in0.frame;
        ++in1.frame;
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
        std::string next_note;
        if (out0.published && read_note(out0, &next_note)) in0.states["note"] = next_note;
        return std::pair{out0, out1};
    };

    const auto warmed = draw_until([&] { return draw_pair({4, 4}, false); }, [&](const auto& pair) {
        return pair.first.published && pair.first.frames >= 2 && is_live_idle(p0) &&
               pair.second.published && pair.second.frames >= 2 && is_live_idle(p1);
    });
    REQUIRE(warmed.first.widgets.size() == 1);
    const auto& field = warmed.first.widgets.front().rect;
    const ImVec2 field_pos{field[0] + field[2] * 0.25f, field[1] + field[3] * 0.5f};

    // Click inside p0's input_text so p0 holds active text focus.
    draw_pair(field_pos, false);
    draw_pair(field_pos, true);
    draw_pair(field_pos, false);
    draw_pair();  // Settle release frame.

    // Idle frame with active text focus: keyboard_captured is true, yet has_pending_input
    // must be false and kick_live must succeed in parallel across both panels.
    {
        surface.begin();
        auto& ctx = *ImGui::GetCurrentContext();
        CHECK(UiPieceInput::keyboard_captured(ctx));
        CHECK(UiPieceInput::keyboard_owner(ctx) == &p0.piece_input());
        CHECK_FALSE(UiPieceInput::has_pending_keyboard_input(ctx));
        CHECK_FALSE(UiPieceInput::has_pending_input(ctx));
        ++in0.frame;
        ++in1.frame;
        CHECK(p0.kick_live(rect0.Min, rect0.Max, in0, {}));
        CHECK(p1.kick_live(rect1.Min, rect1.Max, in1, {}));
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
        CHECK(out0.published);
        CHECK(out1.published);
    }

    // Moving pointer onto sibling p1 without key/text input must still report no pending keyboard input.
    {
        ImGui::GetIO().AddMousePosEvent(420.0f, 90.0f);
        surface.begin();
        auto& ctx = *ImGui::GetCurrentContext();
        CHECK(ctx.IO.MouseDelta.x != 0.0f);
        CHECK(UiPieceInput::keyboard_captured(ctx));
        CHECK_FALSE(UiPieceInput::has_pending_keyboard_input(ctx));
        CHECK_FALSE(UiPieceInput::has_pending_input(ctx));
        ++in0.frame;
        ++in1.frame;
        auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
    }

    // Real character input into focused p0 must report pending keyboard input and defer kick_live on p0.
    {
        ImGui::GetIO().AddInputCharacter('x');
        surface.begin();
        auto& ctx = *ImGui::GetCurrentContext();
        CHECK(UiPieceInput::has_pending_keyboard_input(ctx));
        CHECK(UiPieceInput::has_pending_input(ctx));
        ++in0.frame;
        ++in1.frame;
        CHECK_FALSE(p0.kick_live(rect0.Min, rect0.Max, in0, {}));
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
        std::string typed;
        REQUIRE(read_note(out0, &typed));
        CHECK(typed == "x");
        in0.states["note"] = typed;
    }

    // Following idle frame resumes parallel kick_live across both panels.
    {
        surface.begin();
        auto& ctx = *ImGui::GetCurrentContext();
        CHECK(UiPieceInput::keyboard_captured(ctx));
        CHECK_FALSE(UiPieceInput::has_pending_input(ctx));
        ++in0.frame;
        ++in1.frame;
        CHECK(p0.kick_live(rect0.Min, rect0.Max, in0, {}));
        CHECK(p1.kick_live(rect1.Min, rect1.Max, in1, {}));
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
        CHECK(out0.published);
        CHECK(out1.published);
    }
}

TEST_CASE("ui_piece: single-frame enter click leave defers kick_live before observe") {
    using namespace caliper_ui;
    ScopedLiveWaitClock wait_clock;
    BudgetSurface surface;
    UiFrameLimits limits;
    limits.quality_frame_ms = limits::kQualityFrameMs;

    UiPanelHost p0{UiPanelHost::Mode::Live};
    UiPanelHost p1{UiPanelHost::Mode::Live};
    p0.set_piece("click_leave_p0", "click_leave_p0", R"luau(
local clicks = 0
return { draw = function(_ctx: UiContext)
    if ui.button("Ping", 120, 30) then
        clicks += 1
    end
    ui.text("0123456789")
    state.set("clicks", clicks)
end }
)luau", limits);
    p1.set_piece("click_leave_p1", "click_leave_p1", R"luau(
return { draw = function(ctx: UiContext)
    ui.text("sibling 0123456789 " .. tostring(ctx.frame))
end }
)luau", limits);

    UiFrameInput in0;
    in0.panel_id = "click_leave_p0";
    UiFrameInput in1;
    in1.panel_id = "click_leave_p1";

    const ImRect rect0({20, 20}, {260, 200});
    const ImRect rect1({280, 20}, {560, 200});
    const ImVec2 outside{5.0f, 5.0f};

    const auto warmed = draw_until([&] {
        surface.begin(outside, false);
        ++in0.frame;
        ++in1.frame;
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
        return std::pair{out0, out1};
    }, [&](const auto& pair) {
        return pair.first.published && pair.first.frames >= 2 && is_live_idle(p0) &&
               pair.second.published && pair.second.frames >= 2 && is_live_idle(p1);
    });

    ImVec2 btn_center{0.0f, 0.0f};
    bool found_btn = false;
    for (const auto& w : warmed.first.widgets) {
        if (w.kind == "button" && w.label == "Ping") {
            btn_center = {w.rect[0] + w.rect[2] * 0.5f, w.rect[1] + w.rect[3] * 0.5f};
            found_btn = true;
            break;
        }
    }
    REQUIRE(found_btn);

    // Steady idle frame allows parallel kick_live on both panels.
    {
        surface.begin();
        ++in0.frame;
        ++in1.frame;
        CHECK(p0.kick_live(rect0.Min, rect0.Max, in0, {}));
        CHECK(p1.kick_live(rect1.Min, rect1.Max, in1, {}));
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
    }

    // Single-frame enter + click + leave in InputEventsTrail with final pointer outside all panels:
    // io.MouseDown/Clicked/Released are all false, yet can_kick must defer while uncollected is true.
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigInputTrickleEventQueue = false;
    io.AddMousePosEvent(btn_center.x, btn_center.y);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    io.AddMousePosEvent(outside.x, outside.y);
    {
        surface.begin();
        // Restore trickling after NewFrame() so the private context steps press then release cleanly
        // while the host InputEventsTrail holds all four events from the single host frame.
        io.ConfigInputTrickleEventQueue = true;
        auto& ctx = *ImGui::GetCurrentContext();
        CHECK(ctx.IO.MousePos.x == doctest::Approx(outside.x));
        CHECK(ctx.IO.MousePos.y == doctest::Approx(outside.y));
        CHECK_FALSE(ctx.IO.MouseDown[ImGuiMouseButton_Left]);
        CHECK_FALSE(ctx.IO.MouseClicked[ImGuiMouseButton_Left]);
        CHECK_FALSE(ctx.IO.MouseReleased[ImGuiMouseButton_Left]);
        CHECK_FALSE(UiPieceInput::has_pending_keyboard_input(ctx));
        CHECK(UiPieceInput::has_pending_input(ctx));
        ++in0.frame;
        ++in1.frame;
        CHECK_FALSE(p0.kick_live(rect0.Min, rect0.Max, in0, {}));
        CHECK_FALSE(p1.kick_live(rect1.Min, rect1.Max, in1, {}));

        // After p0 observes and collects the router events, sibling p1 can kick on the same frame.
        // The private context trickles down and up across two private frames, so follow up with one frame
        // to observe the completed button click.
        const auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        CHECK(p1.kick_live(rect1.Min, rect1.Max, in1, {}));
        const auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
        CHECK(out0.published);
        CHECK(out1.published);
        int clicks = 0;
        read_state_int(out0, "clicks", &clicks);
        if (clicks == 0) {
            surface.begin();
            ++in0.frame;
            ++in1.frame;
            const auto next0 = p0.draw(rect0.Min, rect0.Max, in0, {});
            const auto next1 = p1.draw(rect1.Min, rect1.Max, in1, {});
            surface.end();
            REQUIRE_MESSAGE(next0.error.ok(), next0.error.message);
            REQUIRE_MESSAGE(next1.error.ok(), next1.error.message);
            CHECK(next0.published);
            REQUIRE(read_state_int(next0, "clicks", &clicks));
        }
        CHECK(clicks == 1);
    }

    // Queued MouseButton in InputEventsQueue while uncollected is true also defers kick_live.
    {
        surface.begin();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        auto& ctx = *ImGui::GetCurrentContext();
        CHECK_FALSE(UiPieceInput::has_pending_keyboard_input(ctx));
        CHECK(UiPieceInput::has_pending_input(ctx));
        ++in0.frame;
        ++in1.frame;
        CHECK_FALSE(p0.kick_live(rect0.Min, rect0.Max, in0, {}));
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
    }
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    surface.begin();
    ++in0.frame;
    ++in1.frame;
    p0.draw(rect0.Min, rect0.Max, in0, {});
    p1.draw(rect1.Min, rect1.Max, in1, {});
    surface.end();
}

TEST_CASE("ui_piece: queued action batches report pending input symmetrically with can_kick") {
    using namespace caliper_ui;
    ScopedLiveWaitClock wait_clock;
    BudgetSurface surface;
    UiFrameLimits limits;
    limits.quality_frame_ms = limits::kQualityFrameMs;

    ClockScene p0_scene;
    p0_scene.wait_clock = &wait_clock;
    p0_scene.step_ms = 0;

    UiPanelHost p0{UiPanelHost::Mode::Live};
    UiPanelHost p1{UiPanelHost::Mode::Live};
    p0.set_scene_provider(&p0_scene);
    p0.set_piece("queued_batch_p0", "queued_batch_p0", R"luau(
local clicks = 0
return { draw = function(ctx: UiContext)
    local value = state.get("note")
    local text, changed = ui.input_text("Note", if type(value) == "string" then value else "")
    if changed then
        state.set("note", text)
    end
    if ui.button("Ping", 120, 30) then
        clicks += 1
    end
    state.set("clicks", clicks)
    if state.get("use_scene") then
        if scene.begin("hold", 64, 32) then
            scene.finish()
        end
    end
    ui.text("0123456789 K " .. tostring(ctx.frame))
end }
)luau", limits);
    p1.set_piece("queued_batch_p1", "queued_batch_p1", R"luau(
return { draw = function(ctx: UiContext)
    ui.text("sibling 0123456789 " .. tostring(ctx.frame))
end }
)luau", limits);

    UiFrameInput in0;
    in0.panel_id = "queued_batch_p0";
    in0.states = {{"note", ""}, {"use_scene", false}};
    UiFrameInput in1;
    in1.panel_id = "queued_batch_p1";

    const ImRect rect0({12, 12}, {300, 220});
    const ImRect rect1({320, 12}, {620, 220});
    const ImVec2 outside{4.0f, 4.0f};

    auto read_note = [](const UiPanelDrawOutput& out, std::string* value) {
        for (const auto& write : out.state_writes) {
            if (write.id == "note" && write.value.is_string()) {
                *value = write.value.get<std::string>();
                return true;
            }
        }
        return false;
    };

    auto draw_pair = [&](ImVec2 pointer = {-1.0f, -1.0f}, bool down = false) {
        surface.begin(pointer, down);
        ++in0.frame;
        ++in1.frame;
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
        std::string next_note;
        if (out0.published && read_note(out0, &next_note)) in0.states["note"] = next_note;
        return std::pair{out0, out1};
    };

    const auto warmed = draw_until([&] { return draw_pair(outside, false); }, [&](const auto& pair) {
        return pair.first.published && pair.first.frames >= 2 && is_live_idle(p0) &&
               pair.second.published && pair.second.frames >= 2 && is_live_idle(p1);
    });

    ImVec2 field_pos{0.0f, 0.0f};
    ImVec2 btn_center{0.0f, 0.0f};
    bool found_field = false;
    bool found_btn = false;
    for (const auto& w : warmed.first.widgets) {
        if (w.kind == "button" && w.label == "Ping") {
            btn_center = {w.rect[0] + w.rect[2] * 0.5f, w.rect[1] + w.rect[3] * 0.5f};
            found_btn = true;
        } else if (!found_field) {
            field_pos = {w.rect[0] + w.rect[2] * 0.25f, w.rect[1] + w.rect[3] * 0.5f};
            found_field = true;
        }
    }
    REQUIRE(found_field);
    REQUIRE(found_btn);

    auto prepare_p0_ready = [&]() {
        in0.states["use_scene"] = true;
        p0_scene.reset_counts();
        // The worker of p0 waits for the display at each scene call of its piece. Each draw serves
        // at most one such request, because the wait clock ends the wait of the draw at once. The
        // piece makes its last request with scene.finish.
        while (p0_scene.log.empty() || p0_scene.log.back() != "finish") {
            surface.begin();
            ++in0.frame;
            ++in1.frame;
            wait_clock.clock.on_await = [&](std::chrono::steady_clock::duration) {
                wait_clock.advance(2);
                return false;
            };
            auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
            wait_clock.clock.on_await = nullptr;
            auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
            surface.end();
            REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
            REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
        }
        // After its last request the worker completes the frame without the display. The next
        // draw would publish the frame, thus the test waits here without a draw.
        while (p0.busy() && !p0.has_ready_live_frame()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));   // a poll slice
        }
        REQUIRE(p0.has_ready_live_frame());
        REQUIRE_FALSE(p1.busy());
        REQUIRE_FALSE(p1.has_ready_live_frame());
    };

    // Part A: Queued text character arriving on a delayed-publish frame stays in p0.state.batches
    // for frame N+1 and must report true from has_queued_action_batch, has_pending_keyboard_input,
    // and has_pending_input while deferring kick_live.
    draw_pair(field_pos, false);
    draw_pair(field_pos, true);
    draw_pair(field_pos, false);
    draw_pair();
    REQUIRE(UiPieceInput::keyboard_captured(*ImGui::GetCurrentContext()));
    REQUIRE(UiPieceInput::keyboard_owner(*ImGui::GetCurrentContext()) == &p0.piece_input());

    prepare_p0_ready();

    // Frame N: publish p0's prior ready frame while typing 'K' into p0.
    ImGui::GetIO().AddInputCharacter('K');
    const auto pub_text = draw_pair();
    CHECK(pub_text.first.published);
    CHECK(in0.states["note"] == "");
    CHECK_FALSE(p0.busy());
    CHECK_FALSE(p0.has_ready_live_frame());
    in0.states["use_scene"] = false;

    // Frame N+1 (zero new host events): queued text batch is visible to all pending-input queries.
    {
        surface.begin();
        auto& ctx = *ImGui::GetCurrentContext();
        CHECK(p0.piece_input().has_queued_action_batch());
        CHECK_FALSE(p1.piece_input().has_queued_action_batch());
        CHECK(UiPieceInput::has_pending_keyboard_input(ctx));
        CHECK(UiPieceInput::has_pending_input(ctx));
        CHECK_FALSE(UiPieceInput::has_pending_keyboard_input(ctx, /*include_queued_batches=*/false));
        CHECK_FALSE(UiPieceInput::has_pending_input(ctx, /*include_queued_batches=*/false));
        ++in0.frame;
        ++in1.frame;
        CHECK_FALSE(p0.kick_live(rect0.Min, rect0.Max, in0, {}));
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
        CHECK(out0.published);
        std::string typed;
        REQUIRE(read_note(out0, &typed));
        CHECK(typed == "K");
        in0.states["note"] = typed;
    }

    // Frame N+2 (idle): queued batch is drained and parallel kick_live resumes.
    {
        surface.begin();
        auto& ctx = *ImGui::GetCurrentContext();
        CHECK_FALSE(p0.piece_input().has_queued_action_batch());
        CHECK_FALSE(UiPieceInput::has_pending_keyboard_input(ctx));
        CHECK_FALSE(UiPieceInput::has_pending_input(ctx));
        ++in0.frame;
        ++in1.frame;
        CHECK(p0.kick_live(rect0.Min, rect0.Max, in0, {}));
        CHECK(p1.kick_live(rect1.Min, rect1.Max, in1, {}));
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
    }

    // Part B: Queued mouse button release arriving on a delayed-publish frame sets
    // has_queued_action_batch and has_pending_input (but not has_pending_keyboard_input).
    draw_pair(btn_center, false);
    draw_pair(btn_center, true);
    prepare_p0_ready();

    const auto pub_click = draw_pair(btn_center, false);
    CHECK(pub_click.first.published);
    int clicks_during_pub = 0;
    REQUIRE(read_state_int(pub_click.first, "clicks", &clicks_during_pub));
    CHECK(clicks_during_pub == 0);
    CHECK_FALSE(p0.busy());
    CHECK_FALSE(p0.has_ready_live_frame());
    in0.states["use_scene"] = false;

    {
        surface.begin();
        auto& ctx = *ImGui::GetCurrentContext();
        CHECK(p0.piece_input().has_queued_action_batch());
        CHECK_FALSE(UiPieceInput::has_pending_keyboard_input(ctx));
        CHECK(UiPieceInput::has_pending_input(ctx));
        CHECK_FALSE(UiPieceInput::has_pending_input(ctx, /*include_queued_batches=*/false));
        ++in0.frame;
        ++in1.frame;
        CHECK_FALSE(p0.kick_live(rect0.Min, rect0.Max, in0, {}));
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        auto out1 = p1.draw(rect1.Min, rect1.Max, in1, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.message);
        CHECK(out0.published);
        int clicks_after = 0;
        REQUIRE(read_state_int(out0, "clicks", &clicks_after));
        CHECK(clicks_after == 1);
    }

    // Part C: Stopped/released panel must not report a queued action batch from reset/discard_hits.
    p1.stop();
    {
        surface.begin();
        auto& ctx = *ImGui::GetCurrentContext();
        CHECK_FALSE(p1.piece_input().has_queued_action_batch());
        CHECK_FALSE(UiPieceInput::has_pending_input(ctx));
        ++in0.frame;
        CHECK(p0.kick_live(rect0.Min, rect0.Max, in0, {}));
        auto out0 = p0.draw(rect0.Min, rect0.Max, in0, {});
        surface.end();
        REQUIRE_MESSAGE(out0.error.ok(), out0.error.message);
    }
}
