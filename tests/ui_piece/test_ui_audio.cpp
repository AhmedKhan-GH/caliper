// test_ui_audio.cpp: Strict Luau `audio` global gating, type checking, frozen
// sandbox, intra-frame mirror, seek validation/coalescing, action cap, viewer_only
// allowance, and UiLivePanel worker-thread cancellation safety.
#include <doctest/doctest.h>

#include "audio/audio_gate.h"
#include "caliper_codes.gen.h"
#include "env_gen.h"
#include "ui_piece/ui_audio_vm.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_vm.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>
#include <implot3d.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

struct EnvGuard {
    std::string key;
    bool had = false;
    std::string old_val;

    explicit EnvGuard(const char* k) : key(k) {
        if (const char* v = std::getenv(k)) {
            had = true;
            old_val = v;
        }
    }

    void set(const char* v) {
#if defined(_WIN32)
        _putenv_s(key.c_str(), v ? v : "");
#else
        if (v) ::setenv(key.c_str(), v, 1);
        else ::unsetenv(key.c_str());
#endif
    }

    void unset() { set(nullptr); }

    ~EnvGuard() {
        if (had) set(old_val.c_str());
        else unset();
    }
};

class SimpleTextBackend : public caliper_ui::UiBackend {
public:
    std::vector<std::string> texts;
    void text(std::string_view content, bool /*muted*/, bool /*mono*/) override {
        texts.emplace_back(content);
    }
    bool button(std::string_view /*label*/, float /*width*/, float /*height*/) override { return false; }
    std::pair<double, bool> slider(std::string_view /*label*/, double value, double /*min_v*/, double /*max_v*/) override {
        return {value, false};
    }
    std::pair<bool, bool> checkbox(std::string_view /*label*/, bool value) override { return {value, false}; }
    bool plot_begin(std::string_view /*title*/, const caliper_ui::UiPlotOptions& /*opts*/) override { return false; }
    void plot_line(std::string_view /*label*/, const double* /*xs*/, const double* /*ys*/, std::size_t /*count*/) override {}
    void plot_finish() override {}
};

struct HeadlessImGuiSurface {
    HeadlessImGuiSurface() {
        ImGui::CreateContext();
        ImPlot::CreateContext();
        ImPlot3D::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = {520, 320};
        io.DeltaTime = 1.0f / 60.0f;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;
    }

    ~HeadlessImGuiSurface() {
        ImPlot3D::DestroyContext();
        ImPlot::DestroyContext();
        ImGui::DestroyContext();
    }

    void begin() {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("##ui_audio_test_surface", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove);
    }

    void end() {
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
    }
};

caliper_ui::UiFrameInput make_audio_input(const std::string& slot = "speech_audio",
                                          std::uint32_t sample_rate = 16000,
                                          std::uint32_t channels = 1,
                                          std::uint64_t frames = 64000) {
    caliper_ui::UiFrameInput input;
    input.width = 400.0f;
    input.height = 240.0f;
    input.audio.enabled = true;
    caliper_ui::UiAudioClipMeta meta;
    meta.sample_rate = sample_rate;
    meta.channels = channels;
    meta.frames = frames;
    meta.duration_s = static_cast<double>(frames) / static_cast<double>(sample_rate);
    input.audio.clips[slot] = meta;
    return input;
}

}  // namespace

TEST_SUITE("ui_audio") {

TEST_CASE("ui_audio: cached bytecode respects the current audio definitions") {
    EnvGuard audio_env(caliper_env::kAudio);
    const std::string source = "return { draw = function(_ctx: UiContext) audio.play() end }";
    caliper_ui::UiVm vm;
    audio_env.set("1");
    REQUIRE_MESSAGE(vm.load(source), vm.diagnostic().message);

    audio_env.unset();
    CHECK_FALSE(vm.load(source));
    CHECK(vm.diagnostic().code == caliper_codes::kPieceUiTypeError);

    audio_env.set("1");
    CHECK_MESSAGE(vm.load(source), vm.diagnostic().message);
}

TEST_CASE("off-by-default: audio global is nil at runtime and rejected by --!strict") {
    EnvGuard audio_env(caliper_env::kAudio);
    for (const char* mode : {static_cast<const char*>(nullptr), "0"}) {
        if (mode) audio_env.set(mode);
        else audio_env.unset();
        REQUIRE_FALSE(caliper_audio::enabled());

        const std::string strict_use = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        audio.play()
    end,
}
)luau";
        const caliper_ui::UiCheckResult check = caliper_ui::check_and_compile_ui_piece(strict_use);
        CHECK_FALSE(check.ok());

        const std::string runtime_probe = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local g: any = _G
        if type(g.audio) ~= "nil" then
            error("expected audio global to be nil when CALIPER_AUDIO is off")
        end
        ui.text("audio_absent")
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(runtime_probe), vm.diagnostic().code << ": " << vm.diagnostic().message);
        SimpleTextBackend backend;
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
        REQUIRE(backend.texts.size() == 1);
        CHECK(backend.texts[0] == "audio_absent");
    }
}

TEST_CASE("enabled: --!strict accepts all 8 audio signatures, rejects bad types, and freezes global") {
    EnvGuard audio_env(caliper_env::kAudio);
    audio_env.set("1");
    REQUIRE(caliper_audio::enabled());

    const std::string valid_all_eight = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local d0: number = audio.duration()
        local d1: number = audio.duration("speech_audio")
        local sr0: number = audio.sample_rate()
        local sr1: number = audio.sample_rate("speech_audio")
        local ch0: number = audio.channels()
        local ch1: number = audio.channels("speech_audio")
        local p0: boolean = audio.playing()
        local t0: number = audio.position()
        audio.play()
        audio.play("speech_audio")
        audio.seek(1.5)
        audio.pause()
        if not table.isfrozen(audio) then
            error("audio table must be frozen")
        end
        ui.text(string.format("%.1f/%.1f/%d/%d/%d/%d/%s/%.2f",
            d0, d1, sr0, sr1, ch0, ch1, tostring(p0), t0))
    end,
}
)luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(valid_all_eight), vm.diagnostic().code << ": " << vm.diagnostic().message);
    SimpleTextBackend backend;
    caliper_ui::UiFrameInput input = make_audio_input("speech_audio", 16000, 1, 64000);
    const caliper_ui::UiFrameResult res = vm.frame(input, backend);
    REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
    REQUIRE(backend.texts.size() == 1);
    CHECK(backend.texts[0] == "4.0/4.0/16000/16000/1/1/false/0.00");
    REQUIRE(res.audio_actions.size() == 4);
    CHECK(res.audio_actions[0].kind == caliper_ui::UiAudioAction::Kind::play);
    CHECK(res.audio_actions[0].source == "speech_audio");
    CHECK(res.audio_actions[1].kind == caliper_ui::UiAudioAction::Kind::play);
    CHECK(res.audio_actions[2].kind == caliper_ui::UiAudioAction::Kind::seek);
    CHECK(res.audio_actions[2].seconds == doctest::Approx(1.5));
    CHECK(res.audio_actions[3].kind == caliper_ui::UiAudioAction::Kind::pause);

    // Wrong argument types rejected statically by --!strict.
    CHECK_FALSE(caliper_ui::check_and_compile_ui_piece(
        "--!strict\nreturn { draw = function(_ctx: UiContext): () audio.play(123) end }\n").ok());
    CHECK_FALSE(caliper_ui::check_and_compile_ui_piece(
        "--!strict\nreturn { draw = function(_ctx: UiContext): () audio.seek(\"bad\") end }\n").ok());
    CHECK_FALSE(caliper_ui::check_and_compile_ui_piece(
        "--!strict\nreturn { draw = function(_ctx: UiContext): () audio.duration(true) end }\n").ok());

    // Mutating frozen audio table throws at runtime.
    const std::string mutate_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local a: any = audio
        a.play = nil
    end,
}
)luau";
    caliper_ui::UiVm mutate_vm;
    REQUIRE(mutate_vm.load(mutate_src));
    const caliper_ui::UiFrameResult mres = mutate_vm.frame(input, backend);
    CHECK_FALSE(mres.ok());
}

TEST_CASE("enabled: intra-frame mirror, EOF restart, multi-clip resolution, and unknown/missing no-ops") {
    EnvGuard audio_env(caliper_env::kAudio);
    audio_env.set("1");

    const std::string mirror_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        -- Start at EOF (4.0), play() resets intra-frame position to 0.0 and sets playing = true.
        audio.play()
        local p1 = audio.playing()
        local t1 = audio.position()
        audio.seek(2.25)
        local t2 = audio.position()
        audio.pause()
        local p2 = audio.playing()
        local t3 = audio.position()
        -- Unknown source queries return 0 and play("missing") is a safe no-op.
        local u_dur = audio.duration("missing")
        local u_sr = audio.sample_rate("missing")
        local u_ch = audio.channels("missing")
        audio.play("missing")
        ui.text(string.format("%s/%.2f/%.2f/%s/%.2f/%d/%d/%d",
            tostring(p1), t1, t2, tostring(p2), t3, u_dur, u_sr, u_ch))
    end,
}
)luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(mirror_src), vm.diagnostic().code << ": " << vm.diagnostic().message);
    SimpleTextBackend backend;
    caliper_ui::UiFrameInput input = make_audio_input("speech_audio", 16000, 1, 64000);
    input.audio.position_s = 4.0;
    input.audio.active_source = "speech_audio";
    const caliper_ui::UiFrameResult res = vm.frame(input, backend);
    REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
    REQUIRE(backend.texts.size() == 1);
    CHECK(backend.texts[0] == "true/0.00/2.25/false/2.25/0/0/0");
    REQUIRE(res.audio_actions.size() == 3);
    CHECK(res.audio_actions[0].kind == caliper_ui::UiAudioAction::Kind::play);
    CHECK(res.audio_actions[1].kind == caliper_ui::UiAudioAction::Kind::seek);
    CHECK(res.audio_actions[1].seconds == doctest::Approx(2.25));
    CHECK(res.audio_actions[2].kind == caliper_ui::UiAudioAction::Kind::pause);

    // Ambiguous >1 clips with empty active_source: nil returns 0 and play(nil) is a no-op;
    // explicit clip name resolves cleanly.
    const std::string multi_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local nil_dur = audio.duration()
        audio.play()
        local b_dur = audio.duration("clip_b")
        audio.play("clip_b")
        local active_dur = audio.duration()
        ui.text(string.format("%.1f/%.1f/%.1f", nil_dur, b_dur, active_dur))
    end,
}
)luau";
    caliper_ui::UiVm multi_vm;
    REQUIRE(multi_vm.load(multi_src));
    caliper_ui::UiFrameInput multi_in;
    multi_in.audio.enabled = true;
    multi_in.audio.clips["clip_a"] = {16000, 1, 16000, 1.0};
    multi_in.audio.clips["clip_b"] = {48000, 2, 144000, 3.0};
    SimpleTextBackend multi_be;
    const caliper_ui::UiFrameResult multi_res = multi_vm.frame(multi_in, multi_be);
    REQUIRE_MESSAGE(multi_res.ok(), multi_res.error.code << ": " << multi_res.error.message);
    REQUIRE(multi_be.texts.size() == 1);
    CHECK(multi_be.texts[0] == "0.0/3.0/3.0");
    REQUIRE(multi_res.audio_actions.size() == 1);
    CHECK(multi_res.audio_actions[0].source == "clip_b");
}

TEST_CASE("enabled: seek rejects NaN/Inf, clamps bounds, coalesces seeks, enforces 16-action cap, and allows viewer_only") {
    EnvGuard audio_env(caliper_env::kAudio);
    audio_env.set("1");
    caliper_ui::UiFrameInput input = make_audio_input("speech_audio", 16000, 1, 64000);
    SimpleTextBackend backend;

    // Non-finite seeks throw runtime errors.
    for (const char* expr : {"0/0", "math.huge", "-math.huge"}) {
        const std::string bad_seek =
            std::string("--!strict\nreturn { draw = function(_ctx: UiContext): () audio.seek(") + expr + ") end }\n";
        caliper_ui::UiVm vm;
        REQUIRE(vm.load(bad_seek));
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        CHECK_FALSE(res.ok());
        CHECK(res.audio_actions.empty());
    }

    // Clamp [-5, 999] -> [0, 4.0] and coalesce 50 consecutive seeks into 1 action.
    const std::string coalesce_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        audio.seek(-5)
        local lo = audio.position()
        audio.seek(999)
        local hi = audio.position()
        for i = 1, 48 do
            audio.seek(i * 0.05)
        end
        ui.text(string.format("%.1f/%.1f/%.2f", lo, hi, audio.position()))
    end,
}
)luau";
    caliper_ui::UiVm coalesce_vm;
    REQUIRE(coalesce_vm.load(coalesce_src));
    input.viewer_only = true;  // viewer_only must still permit all audio.* calls!
    SimpleTextBackend cbe;
    const caliper_ui::UiFrameResult cres = coalesce_vm.frame(input, cbe);
    REQUIRE_MESSAGE(cres.ok(), cres.error.code << ": " << cres.error.message);
    REQUIRE(cbe.texts.size() == 1);
    CHECK(cbe.texts[0] == "0.0/4.0/2.40");
    REQUIRE(cres.audio_actions.size() == 1);
    CHECK(cres.audio_actions[0].kind == caliper_ui::UiAudioAction::Kind::seek);
    CHECK(cres.audio_actions[0].seconds == doctest::Approx(2.40));

    // >16 non-coalesced actions hit kAudioActionsPerFrameMax with kProgramUiOverLimits.
    const std::string spam_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        for i = 1, 9 do
            audio.play("speech_audio")
            audio.pause()
        end
    end,
}
)luau";
    caliper_ui::UiVm spam_vm;
    REQUIRE(spam_vm.load(spam_src));
    const caliper_ui::UiFrameResult sres = spam_vm.frame(input, backend);
    CHECK_FALSE(sres.ok());
    CHECK(sres.error.code == caliper_codes::kProgramUiOverLimits);
    CHECK(sres.audio_actions.empty());
}

TEST_CASE("enabled: UiLivePanel worker thread transfers UiAudioInfo and audio_actions, and discards on Stop") {
    EnvGuard audio_env(caliper_env::kAudio);
    audio_env.set("1");
    HeadlessImGuiSurface surface;

    caliper_ui::UiPanelHost host(caliper_ui::UiPanelHost::Mode::Live);
    const std::string live_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local dur = audio.duration("speech_audio")
        local sr = audio.sample_rate("speech_audio")
        local ch = audio.channels("speech_audio")
        if dur == 4.0 and sr == 16000 and ch == 2 then
            audio.play("speech_audio")
            audio.seek(1.75)
        end
        ui.text(string.format("%.1f", audio.position()))
    end,
}
)luau";
    host.set_piece("audio_live_panel", "audio_live_panel_v1", live_src);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

    caliper_ui::UiFrameInput input = make_audio_input("speech_audio", 16000, 2, 64000);
    caliper_ui::UiLookColors look;
    caliper_ui::UiPanelDrawOutput published_out;
    bool got_published = false;

    const auto publish_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    std::uint64_t frame_idx = 0;
    while (!got_published && std::chrono::steady_clock::now() < publish_deadline) {
        input.frame = ++frame_idx;
        surface.begin();
        const caliper_ui::UiPanelDrawOutput out = host.draw({0, 0}, {400, 240}, input, look);
        surface.end();
        if (out.published) {
            published_out = out;
            got_published = true;
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
    REQUIRE(got_published);
    CHECK(published_out.error.ok());
    REQUIRE(published_out.audio_actions.size() == 2);
    CHECK(published_out.audio_actions[0].kind == caliper_ui::UiAudioAction::Kind::play);
    CHECK(published_out.audio_actions[0].source == "speech_audio");
    CHECK(published_out.audio_actions[1].kind == caliper_ui::UiAudioAction::Kind::seek);
    CHECK(published_out.audio_actions[1].seconds == doctest::Approx(1.75));

    // Cancelled / Stop frame must never emit audio_actions.
    caliper_ui::UiPanelHost stop_host(caliper_ui::UiPanelHost::Mode::Live);
    const std::string slow_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        audio.play("speech_audio")
        local acc = 0
        for i = 1, 50000000 do
            acc += i % 7
        end
        ui.text(tostring(acc))
    end,
}
)luau";
    stop_host.set_piece("audio_stop_panel", "audio_stop_panel_v1", slow_src);
    REQUIRE_MESSAGE(stop_host.diagnostic().ok(), stop_host.diagnostic().message);

    // Wait for worker VM load to finish and dispatch the slow frame before calling stop().
    caliper_ui::UiFrameInput stop_in = make_audio_input("speech_audio", 16000, 1, 64000);
    const auto stop_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    std::uint64_t stop_frame = 0;
    while (std::chrono::steady_clock::now() < stop_deadline) {
        stop_in.frame = ++stop_frame;
        surface.begin();
        const caliper_ui::UiPanelDrawOutput out = stop_host.draw({0, 0}, {400, 240}, stop_in, look);
        surface.end();
        if (stop_host.busy() || out.running) {
            stop_host.stop();
            break;
        }
        if (out.published) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    stop_host.stop();
    CHECK(stop_host.stopped());

    // After Stop, drawing must never publish audio_actions from the cancelled frame.
    for (int frame = 0; frame < 5; ++frame) {
        stop_in.frame = static_cast<std::uint64_t>(100 + frame);
        surface.begin();
        const caliper_ui::UiPanelDrawOutput out = stop_host.draw({0, 0}, {400, 240}, stop_in, look);
        surface.end();
        CHECK_FALSE(out.published);
        CHECK(out.audio_actions.empty());
    }
}

}  // TEST_SUITE("ui_audio")
