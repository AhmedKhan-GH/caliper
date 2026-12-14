// test_blueprint_audio.cpp: Headless BlueprintRuntime and prepare_ui audio
// integration tests (PCM Luau bypass, StepHistory pinning on play, tick_transport
// suppression during playback, and step-change pause + clip reload).
#include <doctest/doctest.h>

#include "audio/audio_gate.h"
#include "blueprint_runtime/blueprint_prepare.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "blueprint_test_data.h"
#include "env_gen.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/values.h>

#include <imgui.h>
#include <implot.h>
#include <implot3d.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;
using namespace caliper_host;
using namespace blueprint_test;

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

cb::TensorData make_audio_tensor(std::uint32_t sample_rate, std::uint32_t channels, std::uint64_t frames) {
    cb::TensorResult r = cb::TensorData::allocate(
        cb::DType::f32, {static_cast<std::int64_t>(frames), static_cast<std::int64_t>(channels)});
    REQUIRE(r.error.ok());
    float* dst = reinterpret_cast<float*>(r.tensor.mutable_data());
    for (std::uint64_t i = 0; i < frames * channels; ++i) {
        dst[i] = 0.25f * std::sin(static_cast<float>(i) * 0.05f);
    }
    r.tensor.set_sample_rate_hz(sample_rate);
    return r.tensor;
}

blueprint::Piece make_inline_ui_piece(const std::string& name, const std::string& luau) {
    blueprint::Piece p;
    p.name = name;
    p.version = 1;
    p.ui = blueprint::Ui{16.0};
    p.files["ui.luau"] = luau;
    p.hash = cb::programs::piece_hash(p);
    return p;
}

struct HistoryAudioSource final : BlueprintPanelSource {
    cb::StepHistory* history = nullptr;
    std::uint64_t rev = 1;

    PanelData resolve(const blueprint::Blueprint&, std::string_view panel_id) override {
        PanelData d;
        d.panel = std::string(panel_id);
        d.primitive = blueprint::Primitive::ui;
        const cb::CursorState cur = history->cursor();
        const std::int64_t qstep = cur.live ? cur.latest : cur.step;
        if (auto found = history->at("speech_audio", qstep)) {
            SlotData s;
            s.slot = "speech_audio";
            s.binding = "speech_audio";
            s.source = "speech_audio";
            s.kind = SlotData::Kind::tensor;
            s.tensor = found->second;
            s.step = found->first;
            s.snapshot_step = found->first;
            s.generation = static_cast<std::uint64_t>(found->first + 1);
            d.slots.push_back(std::move(s));
            d.sources.push_back({"speech_audio", "speech_audio", caliper::SourceState::ready, found->first});
        }
        return d;
    }

    std::uint64_t generation(const blueprint::Blueprint&, std::string_view) override {
        const cb::CursorState cur = history->cursor();
        const std::int64_t qstep = cur.live ? cur.latest : cur.step;
        return rev * 1000003ull + static_cast<std::uint64_t>(qstep + 17);
    }

    std::uint64_t revision() const override { return rev; }
};

struct HeadlessRuntimeContext {
    HeadlessRuntimeContext() {
        ImGui::CreateContext();
        ImPlot::CreateContext();
        ImPlot3D::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = {640, 400};
        io.DeltaTime = 0.25f;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;
    }

    ~HeadlessRuntimeContext() {
        ImPlot3D::DestroyContext();
        ImPlot::DestroyContext();
        ImGui::DestroyContext();
    }

    void draw_frame(BlueprintRuntime& rt) {
        ImGui::NewFrame();
        const ImVec2 sz = ImGui::GetIO().DisplaySize;
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(sz);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::Begin("##audio_runtime_host", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove);
        rt.draw(ImRect(ImVec2(0, 0), sz), BlueprintLook{});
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

}  // namespace

TEST_SUITE("blueprint_audio") {

TEST_CASE("prepare_ui keeps PCM out of Luau tensors/series and gates UiAudioInfo metadata") {
    EnvGuard audio_env(caliper_env::kAudio);

    const blueprint::Blueprint bp =
        one_panel("[[source]]\nid = \"speech_audio\"\ncatalog = \"live:speech_audio\"",
                  "primitive = \"ui\"\nbind = { speech_audio = \"speech_audio\" }");

    SlotData s;
    s.slot = "speech_audio";
    s.binding = "speech_audio";
    s.source = "speech_audio";
    s.kind = SlotData::Kind::tensor;
    s.tensor = make_audio_tensor(16000, 2, 16000);  // 1.0 s stereo (32,000 floats)
    s.step = 5;
    PanelData d = data({s}, blueprint::Primitive::ui);

    // Off by default: still skips tensors/series (zero PCM in Luau), and audio clips stay empty.
    audio_env.unset();
    const PreparedPanel p_off = prepare_panel(bp, bp.panels[0], d);
    CHECK(p_off.ui.raw_sources.count("speech_audio") == 1);
    CHECK(p_off.ui.tensors.empty());
    CHECK(p_off.ui.series.empty());
    CHECK_FALSE(p_off.ui.audio.enabled);
    CHECK(p_off.ui.audio.clips.empty());

    // Enabled: keeps raw_sources, skips tensors/series, and populates UiAudioInfo metadata.
    audio_env.set("1");
    const PreparedPanel p_on = prepare_panel(bp, bp.panels[0], d);
    CHECK(p_on.ui.raw_sources.count("speech_audio") == 1);
    CHECK(p_on.ui.tensors.empty());
    CHECK(p_on.ui.series.empty());
    CHECK(p_on.ui.audio.enabled);
    REQUIRE(p_on.ui.audio.clips.count("speech_audio") == 1);
    const auto& meta = p_on.ui.audio.clips.at("speech_audio");
    CHECK(meta.sample_rate == 16000);
    CHECK(meta.channels == 2);
    CHECK(meta.frames == 16000);
    CHECK(meta.duration_s == doctest::Approx(1.0));
}

TEST_CASE("BlueprintRuntime pins live StepHistory on play, suppresses tick_transport, and pauses+reloads on step change") {
    EnvGuard audio_env(caliper_env::kAudio);
    EnvGuard backend_env(caliper_env::kAudioBackend);
    audio_env.set("1");
    backend_env.set("null");

    const char* kBpToml = R"toml(
caliper_blueprint = 4

[[source]]
id = "speech_audio"
catalog = "live:speech_audio"
history = 16

[[state]]
id = "cmd"
type = "text"
default = "play"

[[state]]
id = "seen_dur"
type = "number"
default = 0

[[state]]
id = "seen_playing"
type = "boolean"
default = false

[[panel]]
id = "speech"
primitive = "ui"
bind = { speech_audio = "speech_audio" }
)toml";

    blueprint::ParseResult pr = blueprint::parse_toml(kBpToml);
    REQUIRE(pr.ok());
    blueprint::Blueprint bp = pr.blueprint;

    const std::string luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local dur = audio.duration("speech_audio")
        state.set("seen_dur", dur)
        local cmd = state.get("cmd")
        if cmd == "play" then
            audio.play("speech_audio")
            state.set("cmd", "idle")
        elseif cmd == "seek_half" then
            audio.seek(0.5)
            state.set("cmd", "idle")
        elseif cmd == "pause" then
            audio.pause()
            state.set("cmd", "idle")
        end
        state.set("seen_playing", audio.playing())
        ui.text(string.format("dur=%.1f pos=%.2f", dur, audio.position()))
    end,
}
)luau";

    const blueprint::Piece piece = make_inline_ui_piece("speech_audio_test", luau);
    bp.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "p_speech";
    prog.panel = "speech";
    prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);

    cb::StepHistory history;
    history.configure(bp);
    history.append("live:speech_audio", 10, make_audio_tensor(16000, 1, 16000));  // step 10: 1.0 s
    history.append("live:speech_audio", 20, make_audio_tensor(16000, 1, 48000));  // step 20: 3.0 s
    REQUIRE(history.cursor().live);
    REQUIRE(history.cursor().latest == 20);

    cb::ValueStore values;
    values.reset(bp);

    HistoryAudioSource source;
    source.history = &history;

    HeadlessRuntimeContext ctx;
    BlueprintTextures textures;
    BlueprintRuntime runtime(textures, /*live_pieces=*/false);
    runtime.set_isolated();
    runtime.set_instrument_state(&values, &history);
    runtime.set_source(&source);
    runtime.set_blueprint(bp);

    auto state_ref = [](const std::string& id) {
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = id;
        return ref;
    };

    // Frame 1: UI piece calls audio.play("speech_audio") while cursor is live at step 20.
    // Host must pin cursor (live = false, playing = false, step = 20) and start AudioEngine.
    ctx.draw_frame(runtime);
    const auto out1 = runtime.ui_panel_output("speech");
    REQUIRE(out1.has_value());
    REQUIRE_MESSAGE(out1->error.ok(), out1->error.code << ": " << out1->error.message);
    CHECK(runtime.audio_playing());
    CHECK_FALSE(history.cursor().live);
    CHECK_FALSE(history.cursor().playing);
    CHECK(history.cursor().step == 20);
    CHECK(values.value(state_ref("seen_dur")).get<double>() == doctest::Approx(3.0));

    // While audio is playing, even if StepHistory cursor has playing=true, tick_transport is suppressed
    // so step does not auto-advance across large dt frames.
    history.append("live:speech_audio", 30, make_audio_tensor(16000, 1, 32000));
    cb::CursorState transport_play = history.cursor();
    transport_play.playing = true;
    transport_play.speed = 100.0;
    history.set_cursor(transport_play);
    REQUIRE(history.cursor().step == 20);
    REQUIRE(history.cursor().playing);

    ImGui::GetIO().DeltaTime = 0.5f;  // Would advance 50 steps if tick_transport ran!
    ctx.draw_frame(runtime);
    CHECK(runtime.audio_playing());
    CHECK(history.cursor().step == 20);

    // Seek to 0.5 s while playing.
    REQUIRE(values.set_state("cmd", "seek_half", "test", cb::CommandOrigin::ui, nullptr).ok());
    ctx.draw_frame(runtime);
    CHECK(runtime.audio_playing());
    CHECK(runtime.audio_position() >= 0.5);

    // Changing StepHistory step to 10 must pause playback, reset playhead to 0.0,
    // load step 10's retained 1.0 s clip, and never auto-play.
    cb::CursorState step10 = history.cursor();
    step10.step = 10;
    step10.live = false;
    step10.playing = false;
    history.set_cursor(step10);

    ctx.draw_frame(runtime);
    CHECK_FALSE(runtime.audio_playing());
    CHECK(runtime.audio_position() == doctest::Approx(0.0));
    CHECK(values.value(state_ref("seen_dur")).get<double>() == doctest::Approx(1.0));
    CHECK(values.value(state_ref("seen_playing")).get<bool>() == false);

    runtime.shutdown_audio();
    CHECK_FALSE(runtime.audio_playing());
    runtime.clear_blueprint();
}

}  // TEST_SUITE("blueprint_audio")
