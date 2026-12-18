// Behavioral unit tests, Python launch-stage subprocess integration, and headless
// Dear ImGui render tests for src/host/alive/*.
#include "alive/alive_host.h"
#include "alive/alive_ui.h"
#include "pages/view_loading.h"

#include "../../../builder/session/retained_evaluation.h"
#include "device_query.h"
#include "live/live_controls.h"
#include "live/live_source.h"
#include "metrics_store.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <caliper_builder/session/evaluation_scope.h>
#include <caliper_builder/session/session.h>
#include <doctest/doctest.h>
#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif

namespace fs = std::filesystem;
using namespace caliper_alive;
using NetAttachment = caliper_live::NetSource::AttachmentState;

namespace {

constexpr std::int64_t kNsPerMs = 1'000'000LL;
constexpr std::int64_t kNsPerSec = 1'000'000'000LL;

caliper_builder::TensorData evaluation_packet(char id, std::int64_t step, bool single,
                                               std::initializer_list<const char*> roles) {
    nlohmann::json names = nlohmann::json::array();
    for (const char* role : roles) names.push_back({role, {1}});
    const auto header = nlohmann::json{{"format", "instrument_eval/1"}, {"id", std::string(32, id)},
        {"step", step}, {"single", single}, {"views", names}}.dump();
    std::vector<float> floats{static_cast<float>(header.size())};
    floats.insert(floats.end(), header.begin(), header.end());
    floats.resize(floats.size() + roles.size(), 1.0f);
    std::vector<std::uint8_t> bytes(floats.size() * sizeof(float));
    std::memcpy(bytes.data(), floats.data(), bytes.size());
    return caliper_builder::TensorData::from_bytes(
        caliper_builder::DType::f32, {1, static_cast<std::int64_t>(floats.size())}, std::move(bytes)).tensor;
}

struct EvaluationCatalog : caliper_builder::CatalogDataSource {
    std::map<std::string, caliper_builder::ServedData> views;
    std::uint64_t generation(const std::string& id) override {
        const auto it = views.find(id);
        return it == views.end() ? 0 : it->second.generation;
    }
    caliper_builder::ServedData read(const std::string& id, const caliper_builder::ServedRequest&) override {
        const auto it = views.find(id);
        return it == views.end() ? caliper_builder::ServedData{} : it->second;
    }
    void put(const std::string& id, caliper_builder::TensorData tensor, std::int64_t step) {
        auto& data = views[id];
        ++data.generation;
        data.step = step;
        data.tensor = std::move(tensor);
    }
};

fs::path fresh_test_dir(const std::string& name) {
    const fs::path dir = fs::path(CALIPER_ALIVE_TEST_TMP) / name;
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    return dir;
}

void write_bytes(const fs::path& p, const std::string& content) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    REQUIRE(out.is_open());
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    REQUIRE(out.good());
}

void append_bytes(const fs::path& p, const std::string& content) {
    std::ofstream out(p, std::ios::binary | std::ios::app);
    REQUIRE(out.is_open());
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    REQUIRE(out.good());
}

std::string read_text(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE(in.is_open());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

#if !defined(_WIN32)
int run_python_script(const std::string& python_exe,
                      const std::string& script,
                      const std::vector<std::pair<std::string, std::string>>& env_overrides) {
    std::vector<std::string> env_storage;
    if (environ) {
        for (char** p = environ; *p; ++p) {
            const std::string entry(*p);
            const std::size_t eq = entry.find('=');
            const std::string key = (eq == std::string::npos) ? entry : entry.substr(0, eq);
            bool overridden = false;
            for (const auto& kv : env_overrides) {
                if (kv.first == key) {
                    overridden = true;
                    break;
                }
            }
            if (!overridden) env_storage.push_back(entry);
        }
    }
    for (const auto& kv : env_overrides) {
        env_storage.push_back(kv.first + "=" + kv.second);
    }

    std::vector<char*> envp;
    envp.reserve(env_storage.size() + 1);
    for (std::string& s : env_storage) envp.push_back(s.data());
    envp.push_back(nullptr);

    std::string arg0 = python_exe;
    std::string arg1 = "-c";
    std::string arg2 = script;
    char* argv[] = {arg0.data(), arg1.data(), arg2.data(), nullptr};

    pid_t pid = 0;
    const int rc = posix_spawn(&pid, python_exe.c_str(), nullptr, nullptr, argv, envp.data());
    if (rc != 0) return -rc;

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
}
#endif

struct HeadlessImGuiHarness {
    ImGuiContext* prev = ImGui::GetCurrentContext();
    ImGuiContext* ctx = ImGui::CreateContext();
    std::vector<std::string> errors;

    HeadlessImGuiHarness() {
        ImGui::SetCurrentContext(ctx);
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.DisplaySize = ImVec2(1280.0f, 800.0f);
        io.DeltaTime = 1.0f / 60.0f;

        ctx->ErrorCallback = [](ImGuiContext*, void* user, const char* msg) {
            auto* self = static_cast<HeadlessImGuiHarness*>(user);
            self->errors.emplace_back(msg ? msg : "unknown imgui error");
        };
        ctx->ErrorCallbackUserData = this;

        if (!sternbild::load_fonts(sternbild::default_font_paths())) {
            sternbild::load_fonts_from_memory(nullptr, 0, nullptr, 0);
        }
        sternbild::apply_style();
    }

    ~HeadlessImGuiHarness() {
        ctx->ErrorCallback = nullptr;
        ctx->ErrorCallbackUserData = nullptr;
        sternbild::load_fonts_from_memory(nullptr, 0, nullptr, 0);
        ImGui::DestroyContext(ctx);
        ImGui::SetCurrentContext(prev);
    }

    void frame(const std::function<void()>& draw,
               const std::function<void(ImGuiIO&)>& input = nullptr) {
        ImGuiIO& io = ImGui::GetIO();
        if (input) input(io);
        ImGui::NewFrame();
        draw();
        ImGui::Render();
        for (ImTextureData* tex : ImGui::GetPlatformIO().Textures) {
            if (tex->Status == ImTextureStatus_WantCreate || tex->Status == ImTextureStatus_WantUpdates) {
                tex->SetTexID(static_cast<ImTextureID>(static_cast<intptr_t>(1)));
                tex->SetStatus(ImTextureStatus_OK);
            } else if (tex->Status == ImTextureStatus_WantDestroy) {
                tex->SetTexID(ImTextureID_Invalid);
                tex->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    }
};

}  // namespace

// ---- 1. Status-bar Heartbeat ------------------------------------------------

TEST_CASE("alive heartbeat: no pulse when attaching to paused or finished run, pulses only on real step advance") {
    HeartbeatTracker tracker;
    const std::int64_t t0 = 10 * kNsPerSec;

    // Attach to a paused run at step 50: pulse must remain 0.0f.
    HeartbeatInput paused_in;
    paused_in.run_state = "paused";
    paused_in.attached = true;
    paused_in.producer_alive = true;
    paused_in.has_step = true;
    paused_in.step = 50;
    paused_in.now_ns = t0;
    HeartbeatSnapshot snap = tracker.update(paused_in);
    CHECK(snap.run_state == "paused");
    CHECK(snap.has_step);
    CHECK(snap.step == 50);
    CHECK(snap.pulse == doctest::Approx(0.0f));
    CHECK_FALSE(snap.has_rate);
    CHECK(snap.summary_text == "paused \xC2\xB7 step 50");

    // Attach to a finished run: pulse stays 0.0f.
    HeartbeatInput finished_in = paused_in;
    finished_in.run_state = "finished";
    finished_in.step = 100;
    finished_in.now_ns = t0 + kNsPerSec;
    snap = tracker.update(finished_in);
    CHECK(snap.run_state == "finished");
    CHECK(snap.pulse == doctest::Approx(0.0f));

    // Reset and run with exact synthetic arrivals: 8 intervals over 200 ms -> 40.0 steps/s.
    // Under Pure Data [bng] (250 ms hold, 50 ms break):
    //   0 ms: 1.0, 25 ms: 0.9, 50 ms: break (0.0), 75 ms: dark (0.0),
    // 100 ms: 1.0, 125 ms: 0.9, 150 ms: break (0.0), 175 ms: dark (0.0), 200 ms: 1.0.
    tracker.reset();
    std::int64_t t = 20 * kNsPerSec;
    for (int i = 0; i <= 8; ++i) {
        HeartbeatInput run_in;
        run_in.run_state = "running";
        run_in.attached = true;
        run_in.producer_alive = true;
        run_in.has_step = true;
        run_in.step = 100 + i;
        run_in.now_ns = t + i * 25 * kNsPerMs;
        snap = tracker.update(run_in);
        const int phase = i % 4;
        if (phase == 0) {
            CHECK(snap.pulse == doctest::Approx(1.0f));
        } else if (phase == 1) {
            CHECK(snap.pulse == doctest::Approx(0.9f));
        } else {
            CHECK(snap.pulse == doctest::Approx(0.0f));
        }
    }
    const std::int64_t t_last = t + 8 * 25 * kNsPerMs;
    CHECK(snap.run_state == "running");
    CHECK(snap.step == 108);
    CHECK(snap.has_rate);
    CHECK(snap.steps_per_sec == doctest::Approx(40.0).epsilon(1e-6));
    CHECK(snap.summary_text == "running \xC2\xB7 step 108 \xC2\xB7 40.0 steps/s");

    // Decay cleanly over 250 ms without another step arrival.
    CHECK(tracker.pulse_intensity(t_last + HeartbeatTracker::kStepPulseHoldNs / 2) == doctest::Approx(0.5f));
    CHECK(tracker.pulse_intensity(t_last + HeartbeatTracker::kStepPulseHoldNs) == doctest::Approx(0.0f));
    CHECK(tracker.pulse_intensity(t_last + 5 * kNsPerSec) == doctest::Approx(0.0f));

    // Repeated poll at identical step does not re-trigger pulse.
    HeartbeatInput same_step;
    same_step.run_state = "running";
    same_step.attached = true;
    same_step.producer_alive = true;
    same_step.has_step = true;
    same_step.step = 108;
    same_step.now_ns = t_last + 2 * HeartbeatTracker::kStepPulseHoldNs;
    snap = tracker.update(same_step);
    CHECK(snap.pulse == doctest::Approx(0.0f));

    // Pause clears pulse and rate cleanly.
    HeartbeatInput pause_after = same_step;
    pause_after.run_state = "paused";
    pause_after.now_ns = t_last + 3 * HeartbeatTracker::kStepPulseHoldNs;
    snap = tracker.update(pause_after);
    CHECK(snap.pulse == doctest::Approx(0.0f));
    CHECK_FALSE(snap.has_rate);

    // Step reset starts a fresh arrival stretch (epoch boundary).
    HeartbeatInput epoch2;
    epoch2.run_state = "running";
    epoch2.attached = true;
    epoch2.producer_alive = true;
    epoch2.has_step = true;
    epoch2.step = 1;
    epoch2.now_ns = t_last + 5 * kNsPerSec;
    snap = tracker.update(epoch2);
    CHECK(snap.pulse == doctest::Approx(1.0f));
    CHECK_FALSE(snap.has_rate);

    epoch2.step = 6;
    epoch2.now_ns += 500 * kNsPerMs;
    snap = tracker.update(epoch2);
    CHECK(snap.has_rate);
    CHECK(snap.steps_per_sec == doctest::Approx(10.0).epsilon(1e-6));

    // Disconnected producer zeroes pulse.
    epoch2.producer_alive = false;
    epoch2.now_ns += 10 * kNsPerMs;
    snap = tracker.update(epoch2);
    CHECK(snap.run_state == "disconnected");
    CHECK(snap.pulse == doctest::Approx(0.0f));

    // Adapter from real caliper_live::Controls.
    caliper_live::Controls ctl;
    ctl.run_state = "stepping";
    ctl.has_step = true;
    ctl.step = 42;
    const HeartbeatInput from_ctl = heartbeat_from_live(ctl, true, true, t0);
    CHECK(from_ctl.run_state == "stepping");
    CHECK(from_ctl.has_step);
    CHECK(from_ctl.step == 42);
}

TEST_CASE("alive heartbeat: Pure Data [bng] pulse at slow (2 steps/s) and fast (42 steps/s) rates plus launch state") {
    // Slow rate (2 steps/s = 500 ms interval): every step gets a full 250 ms decay with 250 ms dark rest.
    {
        HeartbeatTracker slow;
        const std::int64_t t0 = 100 * kNsPerSec;
        for (int s = 1; s <= 4; ++s) {
            const std::int64_t ts = t0 + static_cast<std::int64_t>(s - 1) * 500 * kNsPerMs;
            HeartbeatInput in;
            in.run_state = "running";
            in.attached = true;
            in.producer_alive = true;
            in.has_step = true;
            in.step = s;
            in.now_ns = ts;
            const HeartbeatSnapshot snap = slow.update(in);
            CHECK(snap.pulse == doctest::Approx(1.0f));
            CHECK(slow.pulse_intensity(ts + 125 * kNsPerMs) == doctest::Approx(0.5f));
            CHECK(slow.pulse_intensity(ts + 250 * kNsPerMs) == doctest::Approx(0.0f));
            CHECK(slow.pulse_intensity(ts + 450 * kNsPerMs) == doctest::Approx(0.0f));
        }
    }

    // Fast rate (42 steps/s ~= 23.81 ms interval): Pure Data [bng] breaks active flash after >= 50 ms
    // into a 50 ms dark break so the halo clearly blinks on real arrivals instead of staying stuck lit.
    {
        HeartbeatTracker fast;
        const std::int64_t t0 = 200 * kNsPerSec;
        const std::int64_t dt_ns = static_cast<std::int64_t>(std::llround(1.0e9 / 42.0));
        int lit_count = 0;
        int dark_count = 0;
        int fresh_peaks = 0;
        std::int64_t last_t = t0;
        for (int i = 0; i < 20; ++i) {
            last_t = t0 + static_cast<std::int64_t>(i) * dt_ns;
            HeartbeatInput in;
            in.run_state = "running";
            in.attached = true;
            in.producer_alive = true;
            in.has_step = true;
            in.step = i + 1;
            in.now_ns = last_t;
            const HeartbeatSnapshot snap = fast.update(in);
            if (snap.pulse > 0.0f) {
                ++lit_count;
                if (snap.pulse == doctest::Approx(1.0f)) ++fresh_peaks;
            } else {
                ++dark_count;
            }
        }
        CHECK(lit_count >= 9);
        CHECK(dark_count >= 6);
        CHECK(fresh_peaks >= 3);

        // Zero timers: once steps stop arriving, pulse finishes decaying and stays 0.0f indefinitely.
        CHECK(fast.pulse_intensity(last_t + HeartbeatTracker::kStepPulseHoldNs) == doctest::Approx(0.0f));
        CHECK(fast.pulse_intensity(last_t + 10 * kNsPerSec) == doctest::Approx(0.0f));
    }

    // Status bar during launch: says "starting" or "starting · <stage>", never "idle" or "disconnected".
    {
        HeartbeatTracker tracker;
        HeartbeatInput launch_in;
        launch_in.run_state = "none";
        launch_in.attached = false;
        launch_in.producer_alive = false;
        launch_in.launch_active = true;
        launch_in.launch_stage = "";
        launch_in.now_ns = 10 * kNsPerSec;

        HeartbeatSnapshot snap = tracker.update(launch_in);
        CHECK(snap.run_state == "starting");
        CHECK(snap.summary_text == "starting");
        CHECK(snap.pulse == doctest::Approx(0.0f));

        launch_in.launch_stage = "starting";
        snap = tracker.update(launch_in);
        CHECK(snap.run_state == "starting");
        CHECK(snap.summary_text == "starting");

        // Even if attached with producer not yet alive during launch, never "disconnected".
        launch_in.attached = true;
        launch_in.producer_alive = false;
        launch_in.launch_stage = "PyTorch import";
        snap = tracker.update(launch_in);
        CHECK(snap.run_state == "starting");
        CHECK(snap.summary_text == "starting \xC2\xB7 PyTorch import");

        // Explicit run_state == "starting" without launch_active also shows starting.
        HeartbeatInput explicit_starting;
        explicit_starting.run_state = "starting";
        explicit_starting.launch_stage = "MPS warm-up";
        explicit_starting.now_ns = 11 * kNsPerSec;
        snap = tracker.update(explicit_starting);
        CHECK(snap.run_state == "starting");
        CHECK(snap.summary_text == "starting \xC2\xB7 MPS warm-up");

        // Once the first active running step arrives, transitions cleanly to "running · step 1" with pulse.
        launch_in.run_state = "running";
        launch_in.attached = true;
        launch_in.producer_alive = true;
        launch_in.has_step = true;
        launch_in.step = 1;
        launch_in.now_ns = 12 * kNsPerSec;
        snap = tracker.update(launch_in);
        CHECK(snap.run_state == "running");
        CHECK(snap.has_step);
        CHECK(snap.step == 1);
        CHECK(snap.summary_text == "running \xC2\xB7 step 1");
        CHECK(snap.pulse == doctest::Approx(1.0f));
    }
}

TEST_CASE("alive heartbeat: allowlist rejects idle/unknown pulses, handles now_ns == 0 and INT64_MIN safely") {
    HeartbeatTracker tracker;

    // Real step arrival at now_ns == 0 must pulse cleanly and decay without relying on > 0 sentinel.
    HeartbeatInput zero_in;
    zero_in.run_state = "running";
    zero_in.attached = true;
    zero_in.producer_alive = true;
    zero_in.has_step = true;
    zero_in.step = 1;
    zero_in.now_ns = 0;
    HeartbeatSnapshot snap = tracker.update(zero_in);
    CHECK(snap.pulse == doctest::Approx(1.0f));
    CHECK(tracker.pulse_intensity(HeartbeatTracker::kStepPulseDecayNs / 2) == doctest::Approx(0.5f));
    CHECK(tracker.pulse_intensity(HeartbeatTracker::kStepPulseDecayNs) == doctest::Approx(0.0f));

    // Transitioning to "idle", "pausing", or unknown state clears prior active pulse immediately,
    // and step advances in those states never pulse.
    HeartbeatInput run_pulse = zero_in;
    run_pulse.step = 2;
    run_pulse.now_ns = 5 * kNsPerSec;
    CHECK(tracker.update(run_pulse).pulse == doctest::Approx(1.0f));

    // Re-arm running pulse before testing the next non-stepping state.
    for (const char* non_stepping : {"idle", "pausing", "warming_up", "unknown_state"}) {
        HeartbeatInput still_in = run_pulse;
        still_in.run_state = non_stepping;
        still_in.now_ns += 10 * kNsPerMs;
        snap = tracker.update(still_in);
        CHECK(snap.pulse == doctest::Approx(0.0f));
        CHECK(tracker.pulse_intensity(still_in.now_ns) == doctest::Approx(0.0f));

        // Even if a step advances while non-stepping, pulse remains 0.0f.
        still_in.step += 1;
        still_in.now_ns += 10 * kNsPerMs;
        snap = tracker.update(still_in);
        CHECK(snap.pulse == doctest::Approx(0.0f));
        CHECK_FALSE(snap.has_rate);

        // Re-arm running pulse before testing the next non-stepping state.
        run_pulse.step = still_in.step + 1;
        run_pulse.now_ns = still_in.now_ns + 10 * kNsPerMs;
        CHECK(tracker.update(run_pulse).pulse == doctest::Approx(1.0f));
    }

    // Extreme negative step/timestamp (INT64_MIN) followed by positive values must not overflow.
    tracker.reset();
    HeartbeatInput min_in;
    min_in.run_state = "running";
    min_in.attached = true;
    min_in.producer_alive = true;
    min_in.has_step = true;
    min_in.step = std::numeric_limits<std::int64_t>::min();
    min_in.now_ns = std::numeric_limits<std::int64_t>::min();
    snap = tracker.update(min_in);
    CHECK(snap.pulse == doctest::Approx(1.0f));

    HeartbeatInput pos_in = min_in;
    pos_in.step = 100;
    pos_in.now_ns = kNsPerSec;
    snap = tracker.update(pos_in);
    CHECK(snap.pulse == doctest::Approx(1.0f));
    CHECK(snap.has_rate);
    CHECK(std::isfinite(snap.steps_per_sec));
    CHECK(snap.steps_per_sec > 0.0);
}

// ---- 2. Per-View Freshness --------------------------------------------------

TEST_CASE("alive freshness: active evaluation compares control checkpoints") {
    FreshnessTracker tracker;
    const std::int64_t wall = kNsPerSec;
    tracker.observe_stamp("reply", ViewStamp{7, wall}, wall);
    tracker.observe_stamp("periodic", ViewStamp{7, wall}, wall);
    tracker.set_source_rhythm("reply", {SourceUpdateKind::on_demand, 1, true, 7});
    FreshnessRunContext run{true, false, 9, 7};
    CHECK_FALSE(tracker.evaluate("reply", wall, run).is_behind);
    run.checkpoint_step = 9;
    CHECK_FALSE(tracker.evaluate("reply", wall, run).is_behind);
    run.checkpoint_step = 10;
    CHECK(tracker.evaluate("reply", wall, run).is_behind);
    CHECK_FALSE(tracker.evaluate("periodic", wall, run).is_behind);
    run.run_paused = true;
    CHECK_FALSE(tracker.evaluate("reply", wall, run).is_behind);
    run.run_paused = false;
    run.checkpoint_step.reset();
    CHECK_FALSE(tracker.evaluate("reply", wall, run).is_behind);
    run.checkpoint_step = 10;
    tracker.set_source_rhythm("reply", {SourceUpdateKind::on_demand, 1, true, kStampAbsent});
    CHECK_FALSE(tracker.evaluate("reply", wall, run).is_behind);
    tracker.set_source_rhythm("reply", {SourceUpdateKind::on_demand, 1, false, 7});
    CHECK_FALSE(tracker.evaluate("reply", wall, run).is_behind);
}

TEST_CASE("alive freshness: behavioral behind rule, pause freeze, header sanitization, skew, and UTC") {
    FreshnessTracker tracker;
    const std::int64_t viewer_ns = 1'765'000'100LL * kNsPerSec;
    const FreshnessRunContext run_148{true, false, 148};

    // Caught up view at run step 148: shows ONLY "step 148", empty age_text, not behind.
    tracker.observe_stamp("live_view", ViewStamp{148, viewer_ns}, viewer_ns);
    ViewFreshness f = tracker.evaluate("live_view", viewer_ns, run_148);
    CHECK(f.has_data);
    CHECK_FALSE(f.is_behind);
    CHECK(f.step == 148);
    CHECK(f.age_seconds == 0);
    CHECK(f.step_text == "step 148");
    CHECK(f.age_text.empty());
    CHECK(f.header_text == "step 148");

    // Even 24 s later, if view step == run step, it is NOT behind and shows ONLY "step 148" (zero time threshold).
    f = tracker.evaluate("live_view", viewer_ns + 24 * kNsPerSec + 900 * kNsPerMs, run_148);
    CHECK_FALSE(f.is_behind);
    CHECK(f.age_seconds == 24);
    CHECK(f.age_text.empty());
    CHECK(f.header_text == "step 148");

    // Under VictoriaMetrics 2 * interval staleness (default cadence 1 -> max gap 2),
    // trailing by 1 or 2 steps is within normal inter-sample gap and NOT behind.
    const FreshnessRunContext run_149{true, false, 149};
    const FreshnessRunContext run_150{true, false, 150};
    f = tracker.evaluate("live_view", viewer_ns, run_149);
    CHECK_FALSE(f.is_behind);
    CHECK(f.expected_cadence == 1);
    CHECK(f.step_text == "step 148");
    CHECK(f.age_text.empty());
    CHECK(f.header_text == "step 148");
    CHECK_FALSE(tracker.evaluate("live_view", viewer_ns, run_150).is_behind);

    // Once run step advances past 148 + 2 * 1 (gap = 3 > 2, even 0 s later!), view IS behind.
    const FreshnessRunContext run_151{true, false, 151};
    f = tracker.evaluate("live_view", viewer_ns, run_151);
    CHECK(f.is_behind);
    CHECK(f.step_text == "step 148");
    CHECK(f.age_text == "updated 0 s ago");
    CHECK(f.header_text == "step 148 \xC2\xB7 updated 0 s ago");

    f = tracker.evaluate("live_view", viewer_ns + 24 * kNsPerSec + 900 * kNsPerMs, run_151);
    CHECK(f.is_behind);
    CHECK(f.age_seconds == 24);
    CHECK(f.age_text == "updated 24 s ago");
    CHECK(f.header_text == "step 148 \xC2\xB7 updated 24 s ago");

    // Behind view with NO valid wall stamp: shows "step 90" without fabricated age.
    tracker.observe_stamp("step_only_view", ViewStamp{90, kStampAbsent}, viewer_ns);
    const ViewFreshness step_only = tracker.evaluate("step_only_view", viewer_ns, run_148);
    CHECK(step_only.has_data);
    CHECK(step_only.is_behind);
    CHECK(step_only.step_text == "step 90");
    CHECK(step_only.age_text.empty());
    CHECK(step_only.header_text == "step 90");

    // Pause freeze: pausing stops age growth and hides age text; resuming shifts wall stamps so pause duration
    // never inflates view age after resume.
    tracker.observe_stamp("pause_view", ViewStamp{90, viewer_ns}, viewer_ns);
    const std::int64_t t_pause = viewer_ns + 10 * kNsPerSec;
    CHECK(tracker.evaluate("pause_view", t_pause, run_148).age_seconds == 10);
    CHECK(tracker.evaluate("pause_view", t_pause, run_148).header_text == "step 90 \xC2\xB7 updated 10 s ago");

    tracker.set_run_paused(true, t_pause);
    const FreshnessRunContext paused_ctx{false, true, 148};
    const ViewFreshness during_pause = tracker.evaluate("pause_view", t_pause + 60 * kNsPerSec, paused_ctx);
    CHECK_FALSE(during_pause.is_behind);
    CHECK(during_pause.age_seconds == 10);
    CHECK(during_pause.age_text.empty());
    CHECK(during_pause.header_text == "step 90");

    // Resume 60 s later: age must resume from 10 s (NOT 70 s!).
    const std::int64_t t_resume = t_pause + 60 * kNsPerSec;
    tracker.set_run_paused(false, t_resume);
    const ViewFreshness at_resume = tracker.evaluate("pause_view", t_resume, run_148);
    CHECK(at_resume.is_behind);
    CHECK(at_resume.age_seconds == 10);
    CHECK(at_resume.header_text == "step 90 \xC2\xB7 updated 10 s ago");
    // Re-observing the unchanged stamp on the next frame must preserve the pause shift.
    tracker.observe_stamp("pause_view", ViewStamp{90, viewer_ns}, t_resume + 5 * kNsPerSec);
    const ViewFreshness after_resume = tracker.evaluate("pause_view", t_resume + 5 * kNsPerSec, run_148);
    CHECK(after_resume.age_seconds == 15);
    CHECK(after_resume.header_text == "step 90 \xC2\xB7 updated 15 s ago");

    // Positive remote clock skew (remote stamp 15 s ahead of viewer): starts at 0 s, never negative, then ages accurately.
    const std::int64_t skewed_remote_ns = viewer_ns + 15 * kNsPerSec;
    tracker.observe_stamp("remote_view", ViewStamp{77, skewed_remote_ns}, viewer_ns);
    CHECK(tracker.evaluate("remote_view", viewer_ns, run_148).age_seconds == 0);
    CHECK(tracker.format_age("remote_view", viewer_ns, run_148) == "updated 0 s ago");
    CHECK(tracker.evaluate("remote_view", viewer_ns + 7 * kNsPerSec, run_148).age_seconds == 7);
    CHECK(tracker.format_age("remote_view", viewer_ns + 7 * kNsPerSec, run_148) == "updated 7 s ago");

    // ISO-8601 UTC parsing (Z, fractional seconds, timezone offset, invalid rejection).
    const auto parsed_epoch = parse_utc_iso8601_ns("1970-01-01T00:00:10.500Z");
    REQUIRE(parsed_epoch.has_value());
    CHECK(*parsed_epoch == 10 * kNsPerSec + 500 * kNsPerMs);

    const auto parsed_offset = parse_utc_iso8601_ns("2026-12-14T10:00:00-02:00");
    const auto parsed_utc = parse_utc_iso8601_ns("2026-12-14T12:00:00Z");
    REQUIRE(parsed_offset.has_value());
    REQUIRE(parsed_utc.has_value());
    CHECK(*parsed_offset == *parsed_utc);
    CHECK_FALSE(parse_utc_iso8601_ns("not-a-timestamp").has_value());

    tracker.observe_utc("utc_view", 12, "2026-12-14T12:00:00Z", *parsed_utc + 5 * kNsPerSec);
    const ViewFreshness utc_f = tracker.evaluate("utc_view", *parsed_utc + 5 * kNsPerSec, run_148);
    CHECK(utc_f.has_data);
    CHECK(utc_f.is_behind);
    CHECK(utc_f.step == 12);
    CHECK(utc_f.age_seconds == 5);
    CHECK(utc_f.header_text == "step 12 \xC2\xB7 updated 5 s ago");

    // Multi-source panel reports the oldest bound source so one stalled input surfaces clearly.
    tracker.observe_panel_sources("probe_panel",
                                  {ViewStamp{148, viewer_ns},
                                   ViewStamp{90, viewer_ns - 24 * kNsPerSec},
                                   ViewStamp{kStampAbsent, kStampAbsent}},
                                  viewer_ns);
    const ViewFreshness panel_f = tracker.evaluate("probe_panel", viewer_ns, run_148);
    CHECK(panel_f.has_data);
    CHECK(panel_f.is_behind);
    CHECK(panel_f.step == 90);
    CHECK(panel_f.age_seconds == 24);
    CHECK(panel_f.step_text == "step 90");
    CHECK(panel_f.age_text == "updated 24 s ago");
    CHECK(panel_f.header_text == "step 90 \xC2\xB7 updated 24 s ago");

    // Internal source ID sanitization for view headers.
    CHECK(sanitize_view_header_info("live:probe_grid").empty());
    CHECK(sanitize_view_header_info("live:model \xC2\xB7 64 pts") == "64 pts");
    CHECK(sanitize_view_header_info("64 pts \xC2\xB7 live:model") == "64 pts");
    CHECK(sanitize_view_header_info("A \xC2\xB7 metric:loss \xC2\xB7 run:r1 \xC2\xB7 eval:e1 \xC2\xB7 data:d1 \xC2\xB7 B") ==
          "A \xC2\xB7 B");
    CHECK(sanitize_view_header_info("MNIST embeddings") == "MNIST embeddings");
}

TEST_CASE("alive freshness: VictoriaMetrics update-rhythm rule and all four STATUS.md cases") {
    // Part A: VictoriaMetrics getScrapeInterval (0.6 quantile of last 20 positive step intervals).
    CHECK(estimate_step_interval({}, 1) == 1);
    CHECK(estimate_step_interval({85}, 5) == 5);
    CHECK(estimate_step_interval({2, 4, 6, 8, 10}, 1) == 2);
    CHECK(estimate_step_interval({0, 1, 2, 4, 6, 8}, 1) == 2);

    // One outlier stall does not poison the 0.6 quantile of 20 intervals.
    std::vector<std::int64_t> with_outlier = {0};
    for (int i = 0; i < 19; ++i) {
        with_outlier.push_back(with_outlier.back() + 2);
    }
    with_outlier.push_back(with_outlier.back() + 40);
    CHECK(estimate_step_interval(with_outlier, 1) == 2);

    // Sliding window uses only the last 20 positive intervals.
    std::vector<std::int64_t> shifted_rhythm = {0};
    for (int i = 0; i < 10; ++i) {
        shifted_rhythm.push_back(shifted_rhythm.back() + 10);
    }
    for (int i = 0; i < 20; ++i) {
        shifted_rhythm.push_back(shifted_rhythm.back() + 3);
    }
    CHECK(estimate_step_interval(shifted_rhythm, 1) == 3);

    // Coalesced wire updates subdivide step span across updates_delta, including bursts > 20 updates.
    {
        FreshnessTracker coalesced;
        const std::int64_t t0 = 1'765'000'200LL * kNsPerSec;
        coalesced.observe_stamp("live:robust.natural", ViewStamp{4, t0}, t0, 1);
        coalesced.observe_stamp("live:robust.natural", ViewStamp{10, t0 + kNsPerSec}, t0 + kNsPerSec, 3);
        const ViewFreshness cf =
            coalesced.evaluate("live:robust.natural", t0 + kNsPerSec, FreshnessRunContext{true, false, 13});
        CHECK(cf.expected_cadence == 2);
        CHECK_FALSE(cf.is_behind);  // 13 - 10 = 3 <= 2 * 2 = 4
        CHECK(coalesced.evaluate("live:robust.natural", t0 + 2 * kNsPerSec, FreshnessRunContext{true, false, 15})
                  .is_behind);  // 15 - 10 = 5 > 4

        // Burst of 77 per-step updates in one UI frame (step 213 -> 290, updates_delta = 77) must keep cadence 1.
        coalesced.observe_stamp("live:conv1.filters", ViewStamp{213, t0}, t0, 1);
        coalesced.observe_stamp("live:conv1.filters", ViewStamp{290, t0 + kNsPerSec}, t0 + kNsPerSec, 77);
        const ViewFreshness burst_f =
            coalesced.evaluate("live:conv1.filters", t0 + kNsPerSec, FreshnessRunContext{true, false, 290});
        CHECK(burst_f.expected_cadence == 1);
        CHECK_FALSE(coalesced.evaluate("live:conv1.filters", t0 + kNsPerSec, FreshnessRunContext{true, false, 292})
                        .is_behind);
        CHECK(coalesced.evaluate("live:conv1.filters", t0 + 2 * kNsPerSec, FreshnessRunContext{true, false, 293})
                  .is_behind);

        // observe_step_history preserves all 20 loaded intervals even if stamp.step lags steps.back() by 1.
        coalesced.observe_stamp("live:series_lag", ViewStamp{39, t0}, t0, 1);
        std::vector<std::int64_t> hist_steps;
        for (std::int64_t s = 0; s <= 40; s += 2) hist_steps.push_back(s);
        coalesced.observe_step_history("live:series_lag", hist_steps);
        const ViewFreshness lag_f =
            coalesced.evaluate("live:series_lag", t0, FreshnessRunContext{true, false, 42});
        CHECK(lag_f.expected_cadence == 2);
        CHECK_FALSE(lag_f.is_behind);

        // Extreme INT64_MIN + 1 .. INT64_MAX boundaries never overflow under UBSan.
        coalesced.observe_stamp(
            "live:extreme", ViewStamp{std::numeric_limits<std::int64_t>::min() + 1, t0}, t0, 1);
        coalesced.observe_stamp(
            "live:extreme", ViewStamp{std::numeric_limits<std::int64_t>::max(), t0 + kNsPerSec}, t0 + kNsPerSec, 4);
        const ViewFreshness ext_f = coalesced.evaluate(
            "live:extreme", t0 + kNsPerSec, FreshnessRunContext{true, false, std::numeric_limits<std::int64_t>::max()});
        CHECK(ext_f.has_data);
        CHECK_FALSE(ext_f.is_behind);
    }

    // Direct RunControls::eval_in_flight_request check on live_controls.h.
    {
        struct FakeEvalSource final : caliper_live::Source {
            uint32_t next_id = 41;
            std::optional<uint64_t> step;
            std::vector<caliper_live::ControlReply> replies;
            bool refuse = false;
            std::string label() const override { return "fake"; }
            std::string script() const override { return "mnist.py"; }
            uint64_t start_unix_ms() const override { return 1000; }
            int32_t producer_pid() const override { return 1234; }
            bool producer_alive() override { return true; }
            bool sync(std::vector<caliper_live::SourceView>*) override { return false; }
            bool take(uint64_t, uint64_t, caliper_live::Snapshot*) override { return false; }
            void release_prev(uint64_t) override {}
            void unclaim(uint64_t) override {}
            void drew(uint64_t, uint64_t, uint64_t) override {}
            uint64_t producer_dropped(uint64_t) override { return 0; }
            void heartbeat() override {}
            bool supports_interpretation() override { return true; }
            bool controls(caliper_live::Controls* out) override {
                if (!step) return false;
                out->has_step = true;
                out->step = *step;
                return true;
            }
            std::vector<caliper_live::ControlReply> take_control_replies() override {
                std::vector<caliper_live::ControlReply> next;
                next.swap(replies);
                return next;
            }
            uint32_t send_control(const std::string&, const std::string&, const caliper_net::Json&, uint32_t,
                                  std::string*) override {
                return refuse ? 0 : next_id++;
            }
        };
        FakeEvalSource fake_src;
        caliper_live::RunControls rc;
        rc.update(&fake_src, 1'000'000ULL);
        CHECK(rc.eval_in_flight_request("owned:lane123") == nullptr);

        caliper_net::Json params = caliper_net::Json::object();
        params.set("reply", "scores");
        caliper_net::Json chunks = caliper_net::Json::array();
        chunks.push("AAAAAA==");
        params.set("data_b64", chunks);
        caliper_net::Json shape = caliper_net::Json::array();
        shape.push(1);
        shape.push(1);
        params.set("shape", shape);

        fake_src.step = 7;
        const caliper_net::Json sent = rc.interpret("run.eval", params, 0);
        CHECK(sent.find("error") == nullptr);
        const auto* scores = rc.eval_in_flight_request("");
        REQUIRE(scores);
        CHECK(scores->id == 41u);
        CHECK(scores->step == 7);
        CHECK(scores->updates("live:eval.reply", "live:eval.reply"));
        CHECK_FALSE(scores->updates("live:eval.output", "live:eval.output"));

        REQUIRE(rc.interpret("run.eval", params, 0).find("error") == nullptr);
        auto full_params = params;
        full_params.set("reply", "full");
        REQUIRE(rc.interpret("run.eval", full_params, 0).find("error") == nullptr);
        CHECK(rc.eval_in_flight_request("")->id == 41u);

        caliper_live::ControlReply reply;
        reply.request_id = 41;
        reply.op = CALIPER_NET_OP_INTERPRET;
        reply.status = CALIPER_NET_STATUS_OK;
        fake_src.replies.push_back(reply);
        fake_src.step = 12;
        rc.update(&fake_src, 1'000'000ULL);
        const auto* full = rc.eval_in_flight_request("");
        REQUIRE(full);
        CHECK(full->id == 42u);
        CHECK(full->step == 12);
        CHECK(full->updates("live:eval.output", "live:eval.output"));
        CHECK(full->updates("live:eval.single.input", "live:eval.single.input"));
        CHECK_FALSE(full->updates("live:eval.reply", "live:eval.reply"));
        CHECK_FALSE(full->updates("live:eval.single.occlusion", "live:eval.own1.stroke"));

        const auto successor = rc.interpret("run.eval", params, 0);
        const auto* successor_id = successor.find("request_id");
        uint64_t alias = 0;
        REQUIRE(successor_id != nullptr);
        REQUIRE(successor_id->get_u64(&alias));
        CHECK(rc.eval_in_flight_request("")->id == 42u);
        fake_src.refuse = true;
        reply.request_id = 42;
        reply.status = CALIPER_NET_STATUS_ERROR;
        fake_src.replies.push_back(reply);
        rc.update(&fake_src, 1'000'000ULL);
        CHECK(rc.eval_in_flight_request("") == nullptr);
        CHECK(rc.interpret("run.eval", caliper_net::Json::object(), static_cast<uint32_t>(alias)).find("error") != nullptr);
        CHECK(rc.interpret("run.eval", params, 0).find("error") != nullptr);
        CHECK(rc.eval_in_flight_request("") == nullptr);
        fake_src.refuse = false;

        fake_src.step.reset();
        params.set("key", "lane123");
        REQUIRE(rc.interpret("run.eval", params, 0).find("error") == nullptr);
        const auto* keyed = rc.eval_in_flight_request("lane123");
        REQUIRE(keyed);
        CHECK_FALSE(keyed->step.has_value());
        CHECK(keyed->updates("live:eval.reply.lane123", "live:eval.reply.lane123"));
        params.set("eval_id", "0123456789abcdef0123456789abcdef");
        REQUIRE(rc.interpret("run.eval", params, 0).find("error") == nullptr);
        const auto* owned = rc.eval_in_flight_request("owned:lane123");
        REQUIRE(owned);
        CHECK(owned->updates("live:eval.reply.lane123", "live:eval.owned.lane123"));
        CHECK_FALSE(owned->updates("live:eval.output", "live:eval.owned.lane123"));
        CHECK(rc.eval_in_flight_request("owned:other") == nullptr);
        const caliper_live::RunControls::EvalDispatch occlusion{99, std::nullopt, false, true, true};
        CHECK(occlusion.updates("live:eval.single.occlusion", "live:eval.own1.stroke"));
        CHECK_FALSE(occlusion.updates("live:eval.reply", "live:eval.own1.stroke"));
        rc.reset();
        CHECK(rc.eval_in_flight_request("owned:lane123") == nullptr);
    }

    // Part B: End-to-end Session + AliveHost verification of all four STATUS.md cases.
    AliveHost& host = alive_host();
    host.reset();

    const fs::path ws = fresh_test_dir("alive_freshness_four_cases");
    write_bytes(ws / "caliper.toml",
                "[workspace]\n"
                "title = \"MNIST Freshness Cases\"\n");

    auto write_saved_instrument = [&](const std::string& id,
                                      const std::string& manifest_slug,
                                      const std::string& title,
                                      const std::string& blueprint_toml) {
        write_bytes(ws / "instruments" / id / (id + ".caliper.toml"),
                    "[instrument]\n"
                    "id = \"ai.caliperapp." + manifest_slug + "\"\n"
                    "name = \"" + title + "\"\n"
                    "version = \"0.1.0\"\n"
                    "summary = \"Freshness test instrument.\"\n"
                    "kind = \"blueprint\"\n"
                    "blueprint = \"" + id + ".blueprint.toml\"\n");
        write_bytes(ws / "instruments" / id / (id + ".blueprint.toml"), blueprint_toml);
    };

    // Case 1 blueprint: Decision Boundary (WGSL program probe_digit_meta with limits.every = 5).
    write_saved_instrument(
        "decision_boundary",
        "decision-boundary",
        "Decision Boundary",
        "caliper_blueprint = 4\n"
        "[instrument]\n"
        "title = \"Decision Boundary\"\n"
        "[[source]]\n"
        "id = \"digit_bank\"\n"
        "catalog = \"live:program.probe_digit_bank\"\n"
        "history = 0\n"
        "[[source]]\n"
        "id = \"digit_meta\"\n"
        "catalog = \"live:program.probe_digit_meta\"\n"
        "[[source]]\n"
        "id = \"retained_digit_meta\"\n"
        "from = \"digit_meta\"\n"
        "transform = [{ op = \"window\", steps = 1 }, { op = \"slice\", axis = 0, index = 0 }]\n"
        "[[source]]\n"
        "id = \"eval_result\"\n"
        "catalog = \"live:eval.classification\"\n"
        "[[source]]\n"
        "id = \"train_accuracy\"\n"
        "catalog = \"live:accuracy\"\n"
        "history = 4096\n"
        "[[source]]\n"
        "id = \"train_loss\"\n"
        "catalog = \"live:loss\"\n"
        "history = 4096\n"
        "[[panel]]\n"
        "id = \"morph_stage\"\n"
        "primitive = \"series\"\n"
        "title = \"Decision Boundary\"\n"
        "bind = { y = [\"digit_bank\", \"eval_result\", \"retained_digit_meta\"] }\n"
        "[[panel]]\n"
        "id = \"digit_selector\"\n"
        "primitive = \"series\"\n"
        "title = \"Test Digits A -> B\"\n"
        "bind = { y = [\"train_accuracy\", \"digit_bank\", \"train_loss\", \"retained_digit_meta\"] }\n"
        "[[program]]\n"
        "id = \"probe_digit_bank\"\n"
        "inputs = [{ source = \"live:probe.images\", var = \"images\" }]\n"
        "output = { kind = \"tensor\", shape = [8] }\n"
        "limits = { every = 20, memory_mb = 16, time_ms = 5.0 }\n"
        "workgroups = [1, 1, 1]\n"
        "wgsl = \"@group(0) @binding(0) var<storage, read> images: array<f32>; @group(0) @binding(1) var<storage, read_write> out: array<f32>; @compute @workgroup_size(8) fn m(@builtin(global_invocation_id) g: vec3<u32>) { out[g.x] = images[g.x]; }\"\n"
        "[[program]]\n"
        "id = \"probe_digit_meta\"\n"
        "inputs = [{ source = \"live:probe.logits\", var = \"logits\" }]\n"
        "output = { kind = \"tensor\", shape = [8] }\n"
        "limits = { every = 5, memory_mb = 16, time_ms = 5.0 }\n"
        "workgroups = [1, 1, 1]\n"
        "wgsl = \"@group(0) @binding(0) var<storage, read> logits: array<f32>; @group(0) @binding(1) var<storage, read_write> out: array<f32>; @compute @workgroup_size(8) fn m(@builtin(global_invocation_id) g: vec3<u32>) { out[g.x] = logits[g.x]; }\"\n");

    // Case 2 blueprint: Digit Occlusion (active sweep on probe_stage + state-only probe_scores with no bind).
    write_saved_instrument(
        "digit_occlusion",
        "digit-occlusion",
        "Digit Occlusion",
        "caliper_blueprint = 4\n"
        "[instrument]\n"
        "title = \"Digit Occlusion\"\n"
        "[[source]]\n"
        "id = \"labels\"\n"
        "catalog = \"live:program.probe_labels\"\n"
        "history = 0\n"
        "[[source]]\n"
        "id = \"images_0\"\n"
        "catalog = \"live:program.probe_images_0\"\n"
        "history = 0\n"
        "[[source]]\n"
        "id = \"eval_result\"\n"
        "catalog = \"live:eval.classification\"\n"
        "[[source]]\n"
        "id = \"loss\"\n"
        "catalog = \"live:loss\"\n"
        "history = 4096\n"
        "[[state]]\n"
        "id = \"gain\"\n"
        "title = \"Gain\"\n"
        "type = \"number\"\n"
        "default = 1.0\n"
        "min = 0.0\n"
        "max = 4.0\n"
        "[[panel]]\n"
        "id = \"probe_stage\"\n"
        "primitive = \"series\"\n"
        "title = \"Digit Probe\"\n"
        "bind = { y = [\"loss\", \"images_0\", \"labels\", \"eval_result\"] }\n"
        "[[panel]]\n"
        "id = \"probe_scores\"\n"
        "primitive = \"ui\"\n"
        "title = \"Scores And Measures\"\n"
        "[[piece]]\n"
        "name = \"gain_inspector\"\n"
        "version = 1\n"
        "description = \"Inline Luau UI piece fixture.\"\n"
        "[[piece.params]]\n"
        "name = \"scale\"\n"
        "type = \"f32\"\n"
        "default = 1.0\n"
        "min = 0.0\n"
        "max = 4.0\n"
        "[piece.ui]\n"
        "frame_ms = 4.0\n"
        "[piece.files]\n"
        "ui = '''\n"
        "--!strict\n"
        "local function draw(ctx: UiContext): ()\n"
        "    local raw_gain: any = state.get(\"gain\")\n"
        "    local gain: number = if type(raw_gain) == \"number\" then raw_gain else (params.get(\"scale\") or 1.0)\n"
        "    local next_gain, changed = ui.slider(\"Gain\", gain, 0.0, 4.0)\n"
        "    if changed then\n"
        "        state.set(\"gain\", next_gain)\n"
        "    end\n"
        "    ui.text_mono(string.format(\"gain=%.2f (%.0fx%.0f)\", gain, ctx.width, ctx.height))\n"
        "end\n"
        "return { draw = draw }\n"
        "'''\n"
        "[[program]]\n"
        "id = \"probe_scores_ui\"\n"
        "title = \"Scores And Measures\"\n"
        "piece = { name = \"gain_inspector\", version = 1, from = \"inline\", hash = \"sha256:31363f30efea75b3d5b0b7995b41b6c85bf3a708c97a5922f78aba923c4c8f50\" }\n"
        "panel = \"probe_scores\"\n"
        "params = { scale = 1.0 }\n");

    // Case 3 blueprint: Spatial Robustness (eval.reply.landscape/scan/grid + 2-step robust.* series).
    write_saved_instrument(
        "spatial_robustness",
        "spatial-robustness",
        "Spatial Robustness",
        "caliper_blueprint = 4\n"
        "[instrument]\n"
        "title = \"Spatial Robustness\"\n"
        "[[source]]\n"
        "id = \"eval_reply_scan\"\n"
        "catalog = \"live:eval.reply.scan\"\n"
        "[[source]]\n"
        "id = \"eval_reply_landscape\"\n"
        "catalog = \"live:eval.reply.landscape\"\n"
        "[[source]]\n"
        "id = \"eval_reply_grid\"\n"
        "catalog = \"live:eval.reply.grid\"\n"
        "[[source]]\n"
        "id = \"robust_draws\"\n"
        "catalog = \"live:program.robust_draws\"\n"
        "history = 1024\n"
        "[[source]]\n"
        "id = \"robust_natural\"\n"
        "catalog = \"live:robust.natural\"\n"
        "history = 4096\n"
        "[[source]]\n"
        "id = \"robust_random\"\n"
        "catalog = \"live:robust.random\"\n"
        "history = 4096\n"
        "[[source]]\n"
        "id = \"robust_worst\"\n"
        "catalog = \"live:robust.worst10\"\n"
        "history = 4096\n"
        "[[source]]\n"
        "id = \"images_0\"\n"
        "catalog = \"live:program.probe_images_0\"\n"
        "history = 0\n"
        "[[panel]]\n"
        "id = \"landscape\"\n"
        "primitive = \"series\"\n"
        "title = \"Spatial Robustness\"\n"
        "bind = { y = [\"images_0\", \"eval_reply_landscape\", \"robust_draws\"] }\n"
        "[[panel]]\n"
        "id = \"probe_scores\"\n"
        "primitive = \"series\"\n"
        "title = \"Scores And Measures\"\n"
        "bind = { y = [\"images_0\", \"eval_reply_scan\", \"eval_reply_grid\"] }\n"
        "[[panel]]\n"
        "id = \"robustness_chart\"\n"
        "primitive = \"series\"\n"
        "title = \"Accuracy Over Training\"\n"
        "bind = { y = [\"robust_natural\", \"robust_random\", \"robust_worst\"] }\n");

    // Case 4 blueprint: Stroke Evidence (on-demand eval.single.* across 5 panels + conv1.filters on pool_inspector).
    write_saved_instrument(
        "stroke_evidence",
        "stroke-evidence",
        "Stroke Evidence",
        "caliper_blueprint = 4\n"
        "[instrument]\n"
        "title = \"Stroke Evidence\"\n"
        "[[source]]\n"
        "id = \"eval_input\"\n"
        "catalog = \"live:eval.single.input\"\n"
        "history = 64\n"
        "[[source]]\n"
        "id = \"eval_result\"\n"
        "catalog = \"live:eval.single.classification\"\n"
        "history = 64\n"
        "[[source]]\n"
        "id = \"eval_conv1\"\n"
        "catalog = \"live:eval.single.conv1.act\"\n"
        "history = 64\n"
        "[[source]]\n"
        "id = \"eval_fc1\"\n"
        "catalog = \"live:eval.single.dropout2.act\"\n"
        "history = 64\n"
        "[[source]]\n"
        "id = \"eval_probs\"\n"
        "catalog = \"live:eval.single.probs\"\n"
        "history = 64\n"
        "[[source]]\n"
        "id = \"eval_reply\"\n"
        "catalog = \"live:eval.reply.evidence\"\n"
        "history = 64\n"
        "[[source]]\n"
        "id = \"conv1_filters\"\n"
        "catalog = \"live:conv1.filters\"\n"
        "[[panel]]\n"
        "id = \"draw_pad\"\n"
        "primitive = \"series\"\n"
        "title = \"Digit Canvas\"\n"
        "bind = { y = [\"eval_input\", \"eval_probs\", \"eval_result\"] }\n"
        "[[panel]]\n"
        "id = \"conv_layers\"\n"
        "primitive = \"series\"\n"
        "title = \"Convolutional Layers\"\n"
        "bind = { y = [\"eval_conv1\", \"eval_probs\", \"eval_result\"] }\n"
        "[[panel]]\n"
        "id = \"pool_inspector\"\n"
        "primitive = \"series\"\n"
        "title = \"MaxPool & Channel Detail\"\n"
        "bind = { y = [\"conv1_filters\", \"eval_conv1\", \"eval_probs\", \"eval_result\"] }\n"
        "[[panel]]\n"
        "id = \"dense_layers\"\n"
        "primitive = \"series\"\n"
        "title = \"Dense Layers & Profile\"\n"
        "bind = { y = [\"eval_conv1\", \"eval_fc1\", \"eval_probs\", \"eval_result\"] }\n"
        "[[panel]]\n"
        "id = \"evidence\"\n"
        "primitive = \"series\"\n"
        "title = \"Stroke Evidence\"\n"
        "bind = { y = [\"eval_result\", \"eval_reply\"] }\n");

    caliper_builder::SessionOptions sess_opts;
    sess_opts.scope_instrument_evaluations = true;
    auto opened_ws = caliper_builder::Session::open(ws.string(), sess_opts);
    REQUIRE_MESSAGE(opened_ws.error.ok(), opened_ws.error.code << ": " << opened_ws.error.message);
    std::unique_ptr<caliper_builder::Session> session = std::move(opened_ws.session);
    const auto evaluations = std::make_shared<EvaluationCatalog>();
    REQUIRE(session->data_sources().set(caliper_builder::CatalogKind::live, evaluations));

    auto open_instrument = [&](const std::string& id) {
        caliper_builder::CommandInvocation inv;
        inv.name = "instrument.open";
        inv.args = {{"id", id}};
        inv.origin = caliper_builder::CommandOrigin::ui;
        const auto res = session->invoke(std::move(inv));
        REQUIRE_MESSAGE(res.ok, res.error.code << ": " << res.error.message);
        REQUIRE(session->displayed_open_blueprint().has_value());
    };

    auto strip_live = [](std::string_view wire_cat) -> std::string {
        constexpr std::string_view kPrefix = "live:";
        if (wire_cat.rfind(kPrefix, 0) == 0) return std::string(wire_cat.substr(kPrefix.size()));
        return std::string(wire_cat);
    };

    auto eval_lane_key = [](std::string_view wire_cat) -> std::string {
        if (wire_cat.rfind(caliper_builder::kOwnedEvalPrefix, 0) == 0) {
            return "owned:" + std::string(wire_cat.substr(caliper_builder::kOwnedEvalPrefix.size()));
        }
        if (wire_cat.rfind(caliper_builder::kOwnedSingleEvalPrefix, 0) == 0) {
            return "owned:" + std::string(wire_cat.substr(caliper_builder::kOwnedSingleEvalPrefix.size()));
        }
        return std::string();
    };

    AliveHostFrameInput in;
    in.steady_now_ns = 50 * kNsPerSec;
    in.wall_now_ns = 1'765'500'000LL * kNsPerSec;
    in.renderer_name = "metal";
    in.managed_run_id = "mnist-freshness-1";
    in.managed_run_state = "running";
    in.attached = true;
    in.producer_alive = true;
    in.live_session = "sess-freshness-1";
    in.live_run_state = "running";
    in.session = session.get();

    // ---- Case 1: Decision Boundary (limits.every = 5) ----
    open_instrument("decision_boundary");
    {
        const auto open_bp = session->displayed_open_blueprint();
        REQUIRE(open_bp.has_value());
        const auto& bp = open_bp->blueprint;
        const auto* eval_src = bp.find_source("eval_result");
        REQUIRE(eval_src != nullptr);
        REQUIRE(!eval_src->evaluation_catalog.empty());
        const std::string eval_wire = strip_live(eval_src->evaluation_catalog);

        // First pass of probe_digit_meta at step 85; steps 86..95 are within 2 * 5 = 10 steps -> NOT behind.
        for (std::int64_t s = 85; s <= 95; ++s) {
            in.steady_now_ns += 100 * kNsPerMs;
            if (s > 85) in.wall_now_ns += 400 * kNsPerMs;
            in.live_step = s;
            in.live_views = {
                ObservedLiveView{"loss", static_cast<std::uint64_t>(s), s, 0, std::nullopt},
                ObservedLiveView{"accuracy", static_cast<std::uint64_t>(s), s, 0, std::nullopt},
                ObservedLiveView{"program.probe_digit_bank", 1, 80, 0, std::nullopt},
                ObservedLiveView{"program.probe_digit_meta", 1, 85, 0, std::nullopt},
                ObservedLiveView{eval_wire, 1, 85, 0, std::nullopt},
            };
            host.sync(in);

            const auto sel = query_panel_header_freshness("digit_selector");
            const auto stg = query_panel_header_freshness("morph_stage");
            REQUIRE(sel.has_value());
            REQUIRE(stg.has_value());
            CHECK_FALSE(sel->is_behind);
            CHECK(sel->age_text.empty());
            CHECK_FALSE(stg->is_behind);
            CHECK(stg->age_text.empty());
        }

        // At step 96 while probe_digit_meta is still stuck at 85 (gap 11 > 10), both panels turn gold.
        in.steady_now_ns += 100 * kNsPerMs;
        in.wall_now_ns += 400 * kNsPerMs;
        in.live_step = 96;
        in.live_views[0].step = 96;
        in.live_views[0].updates = 96;
        in.live_views[1].step = 96;
        in.live_views[1].updates = 96;
        host.sync(in);
        {
            const auto sel = query_panel_header_freshness("digit_selector");
            const auto stg = query_panel_header_freshness("morph_stage");
            REQUIRE(sel.has_value());
            REQUIRE(stg.has_value());
            CHECK(sel->is_behind);
            CHECK(sel->step_text == "step 85");
            CHECK(!sel->age_text.empty());
            CHECK(stg->is_behind);
            CHECK(stg->step_text == "step 85");
            CHECK(!stg->age_text.empty());
        }

        // Next pass of probe_digit_meta at step 96 clears behind immediately; two regular every = 5 passes
        // at steps 101 and 106 restore the empirical 5-step rhythm ({85, 96, 101, 106} -> q0.6 = 5).
        in.steady_now_ns += 50 * kNsPerMs;
        in.wall_now_ns += 50 * kNsPerMs;
        in.live_views[3].step = 96;
        in.live_views[3].updates = 2;
        host.sync(in);
        CHECK_FALSE(query_panel_header_freshness("digit_selector")->is_behind);
        CHECK_FALSE(query_panel_header_freshness("morph_stage")->is_behind);

        for (std::int64_t reg_s : {101LL, 106LL}) {
            in.steady_now_ns += 100 * kNsPerMs;
            in.wall_now_ns += 100 * kNsPerMs;
            in.live_step = reg_s;
            in.live_views[0].step = reg_s;
            in.live_views[0].updates = static_cast<std::uint64_t>(reg_s);
            in.live_views[1].step = reg_s;
            in.live_views[1].updates = static_cast<std::uint64_t>(reg_s);
            in.live_views[3].step = reg_s;
            in.live_views[3].updates += 1;
            host.sync(in);
        }

        // Runtime ProgramStatus::every override (e.g. script scaled cadence to every = 8):
        // trailing by 15 steps (121 - 106 <= 2 * 8 = 16) stays healthy; +17 steps (123 - 106) turns gold.
        caliper_builder::ProgramStatus ps_meta;
        ps_meta.id = "probe_digit_meta";
        ps_meta.state = "running";
        ps_meta.every_min = 5;
        ps_meta.every = 8;
        in.program_statuses = {ps_meta};
        in.live_step = 121;
        in.live_views[0].step = 121;
        in.live_views[0].updates = 121;
        in.live_views[1].step = 121;
        in.live_views[1].updates = 121;
        host.sync(in);
        CHECK_FALSE(query_panel_header_freshness("digit_selector")->is_behind);

        in.wall_now_ns += 2 * kNsPerSec;
        in.live_step = 123;  // 123 - 106 = 17 > 16
        in.live_views[0].step = 123;
        in.live_views[0].updates = 123;
        in.live_views[1].step = 123;
        in.live_views[1].updates = 123;
        host.sync(in);
        CHECK(query_panel_header_freshness("digit_selector")->is_behind);

        // Pause and resume across AliveHost::sync must preserve frozen age without dual-stamp reset.
        const std::int64_t t_before_pause = in.wall_now_ns;
        const auto pre_pause_age = query_panel_header_freshness("digit_selector")->age_text;
        CHECK(!pre_pause_age.empty());
        in.live_run_state = "paused";
        host.sync(in);
        in.wall_now_ns = t_before_pause + 45 * kNsPerSec;
        host.sync(in);
        CHECK_FALSE(query_panel_header_freshness("digit_selector")->is_behind);
        CHECK(query_panel_header_freshness("digit_selector")->age_text.empty());

        in.live_run_state = "running";
        host.sync(in);
        host.sync(in);  // Second consecutive frame verifies zero dual-stamp ping-pong!
        CHECK(query_panel_header_freshness("digit_selector")->is_behind);
        CHECK(query_panel_header_freshness("digit_selector")->age_text == pre_pause_age);
        in.program_statuses.clear();

        // Announced unreceived view (updates == 0, step == kStampAbsent) never gets a false stamp,
        // while a stepless live view (updates > 0, step == kStampAbsent) advances to run_step on each update.
        in.live_views.push_back(ObservedLiveView{"unreceived.tensor", 0, kStampAbsent, 0, std::nullopt});
        in.live_views.push_back(ObservedLiveView{"stepless.tensor", 1, kStampAbsent, 0, std::nullopt});
        in.live_step = 124;
        host.sync(in);
        CHECK_FALSE(host.freshness().evaluate("live:unreceived.tensor", in.wall_now_ns).has_data);
        CHECK(host.freshness().evaluate("live:stepless.tensor", in.wall_now_ns).step == 124);

        in.live_step = 128;
        in.live_views.back().updates = 2;
        host.sync(in);
        CHECK_FALSE(host.freshness().evaluate("live:unreceived.tensor", in.wall_now_ns).has_data);
        const ViewFreshness stepless_f = host.freshness().evaluate(
            "live:stepless.tensor", in.wall_now_ns, FreshnessRunContext{true, false, 128});
        CHECK(stepless_f.step == 128);
        CHECK_FALSE(stepless_f.is_behind);
    }

    // ---- Case 3 first, then Case 2: also proves switching from Spatial Robustness (bound probe_scores)
    //      to Digit Occlusion (state-only probe_scores with empty bind) leaves zero stale gold/stamps! ----
    open_instrument("spatial_robustness");
    {
        const auto open_bp = session->displayed_open_blueprint();
        REQUIRE(open_bp.has_value());
        const auto& bp = open_bp->blueprint;
        const auto* land_src = bp.find_source("eval_reply_landscape");
        const auto* scan_src = bp.find_source("eval_reply_scan");
        const auto* grid_src = bp.find_source("eval_reply_grid");
        REQUIRE(land_src != nullptr);
        REQUIRE(scan_src != nullptr);
        REQUIRE(grid_src != nullptr);
        const std::string land_wire = strip_live(land_src->evaluation_catalog);
        const std::string scan_wire = strip_live(scan_src->evaluation_catalog);
        const std::string grid_wire = strip_live(grid_src->evaluation_catalog);

        // Feed --probe-every 2 steps 190..200 on robust.*, then step 201 where eval.reply.landscape
        // advances run_step to 201 while robust.* sits at 200 (the exact STATUS.md Case 3 scenario).
        std::uint64_t rob_updates = 0;
        for (std::int64_t s = 190; s <= 200; s += 2) {
            ++rob_updates;
            in.steady_now_ns += 100 * kNsPerMs;
            in.wall_now_ns += 200 * kNsPerMs;
            in.live_step = s;
            evaluations->put(land_src->evaluation_catalog, evaluation_packet('a', s, false, {"reply"}), s);
            evaluations->put(scan_src->evaluation_catalog, evaluation_packet('b', s, false, {"reply"}), s);
            evaluations->put(grid_src->evaluation_catalog, evaluation_packet('c', 198, false, {"reply"}), 198);
            in.live_views = {
                ObservedLiveView{"program.probe_images_0", 1, 180, 0, std::nullopt},
                ObservedLiveView{"program.robust_draws", static_cast<std::uint64_t>(s), s, 0, std::nullopt},
                ObservedLiveView{"robust.natural", rob_updates, s, 0, std::nullopt},
                ObservedLiveView{"robust.random", rob_updates, s, 0, std::nullopt},
                ObservedLiveView{"robust.worst10", rob_updates, s, 0, std::nullopt},
                ObservedLiveView{land_wire, static_cast<std::uint64_t>(s), s, 0, std::nullopt},
                ObservedLiveView{scan_wire, static_cast<std::uint64_t>(s), s, 0, std::nullopt},
                ObservedLiveView{grid_wire, 1, 198, 0, std::nullopt},
            };
            host.sync(in);
        }

        const std::int64_t t_at_200 = in.wall_now_ns;
        in.steady_now_ns += 100 * kNsPerMs;
        in.wall_now_ns = t_at_200 + 200 * kNsPerMs;
        in.live_step = 201;
        evaluations->put(land_src->evaluation_catalog, evaluation_packet('a', 201, false, {"reply"}), 201);
        evaluations->put(scan_src->evaluation_catalog, evaluation_packet('b', 201, false, {"reply"}), 201);
        in.live_views[1].step = 201;
        in.live_views[1].updates = 201;
        in.live_views[5].step = 201;
        in.live_views[5].updates = 201;
        in.live_views[6].step = 201;
        in.live_views[6].updates = 201;
        host.sync(in);

        const auto land_f = query_panel_header_freshness("landscape");
        const auto scores_f = query_panel_header_freshness("probe_scores");
        const auto chart_f = query_panel_header_freshness("robustness_chart");
        REQUIRE(land_f.has_value());
        REQUIRE(scores_f.has_value());
        REQUIRE(chart_f.has_value());
        CHECK_FALSE(land_f->is_behind);
        CHECK_FALSE(scores_f->is_behind);
        CHECK(scores_f->step_text == "step 201");
        CHECK_FALSE(chart_f->is_behind);  // 201 - 200 = 1 <= 2 * 2 = 4 -> NOT behind!
        CHECK(chart_f->step_text == "step 200");
        CHECK(chart_f->age_text.empty());

        // Real stall on robust.*: training advances to step 205 (gap 5 > 4) 3 s after step 200.
        in.steady_now_ns += 3 * kNsPerSec;
        in.wall_now_ns = t_at_200 + 3 * kNsPerSec;
        in.live_step = 205;
        in.live_views[1].step = 205;
        in.live_views[1].updates = 205;
        in.live_views[5].step = 205;
        in.live_views[5].updates = 205;
        in.live_views[6].step = 205;
        in.live_views[6].updates = 205;
        host.sync(in);
        {
            const auto stalled_chart = query_panel_header_freshness("robustness_chart");
            REQUIRE(stalled_chart.has_value());
            CHECK(stalled_chart->is_behind);
            CHECK(stalled_chart->step_text == "step 200");
            CHECK(stalled_chart->age_text == "updated 3 s ago");
            CHECK_FALSE(query_panel_header_freshness("landscape")->is_behind);
        }

        // Recovery at step 206 clears gold and age text immediately.
        ++rob_updates;
        in.steady_now_ns += 200 * kNsPerMs;
        in.wall_now_ns += 200 * kNsPerMs;
        in.live_step = 206;
        in.live_views[1].step = 206;
        in.live_views[1].updates = 206;
        in.live_views[2].step = 206;
        in.live_views[2].updates = rob_updates;
        in.live_views[3].step = 206;
        in.live_views[3].updates = rob_updates;
        in.live_views[4].step = 206;
        in.live_views[4].updates = rob_updates;
        host.sync(in);
        {
            const auto recovered_chart = query_panel_header_freshness("robustness_chart");
            REQUIRE(recovered_chart.has_value());
            CHECK_FALSE(recovered_chart->is_behind);
            CHECK(recovered_chart->step_text == "step 206");
            CHECK(recovered_chart->age_text.empty());
        }
    }

    // ---- Case 2: Digit Occlusion (active sweep on probe_stage + empty-bind probe_scores) ----
    open_instrument("digit_occlusion");
    {
        const auto open_bp = session->displayed_open_blueprint();
        REQUIRE(open_bp.has_value());
        const auto& bp = open_bp->blueprint;
        const auto* eval_src = bp.find_source("eval_result");
        REQUIRE(eval_src != nullptr);
        const std::string eval_wire = strip_live(eval_src->evaluation_catalog);
        const std::string lane_key = eval_lane_key(eval_src->evaluation_catalog);

        for (std::uint32_t sweep_req = 1; sweep_req <= 4; ++sweep_req) {
            const std::int64_t s = 210 + static_cast<std::int64_t>(sweep_req);
            in.steady_now_ns += 100 * kNsPerMs;
            in.wall_now_ns += 100 * kNsPerMs;
            in.live_step = s;
            in.in_flight_eval_requests = {{lane_key, {sweep_req, std::nullopt, true}}};
            evaluations->put(eval_src->evaluation_catalog, evaluation_packet('d', s, false, {"reply"}), s);
            in.live_views = {
                ObservedLiveView{"loss", static_cast<std::uint64_t>(s), s, 0, std::nullopt},
                ObservedLiveView{"program.probe_images_0", 1, 200, 0, std::nullopt},
                ObservedLiveView{"program.probe_labels", 1, 200, 0, std::nullopt},
                ObservedLiveView{eval_wire, sweep_req, s, 0, std::nullopt},
            };
            host.sync(in);

            const auto stage_f = query_panel_header_freshness("probe_stage");
            REQUIRE(stage_f.has_value());
            CHECK_FALSE(stage_f->is_behind);
            CHECK(stage_f->age_text.empty());
            // State-only probe_scores has empty bind and must NOT inherit Spatial Robustness stamps.
            CHECK_FALSE(query_panel_header_freshness("probe_scores").has_value());
        }
        in.in_flight_eval_requests.clear();
    }

    // ---- Case 4: Stroke Evidence (on-demand eval.single.* idle across 77 training steps + stalled eval) ----
    open_instrument("stroke_evidence");
    {
        const auto open_bp = session->displayed_open_blueprint();
        REQUIRE(open_bp.has_value());
        const auto& bp = open_bp->blueprint;
        const auto* single_src = bp.find_source("eval_input");
        const auto* reply_src = bp.find_source("eval_reply");
        REQUIRE(single_src != nullptr);
        REQUIRE(reply_src != nullptr);
        const std::string single_wire = strip_live(single_src->evaluation_catalog);
        const std::string reply_wire = strip_live(reply_src->evaluation_catalog);
        const std::string single_lane = eval_lane_key(single_src->evaluation_catalog);
        auto full_packet = [](char id, std::int64_t step) {
            return evaluation_packet(id, step, true, {"input", "classification", "conv1.act", "dropout2.act", "probs"});
        };

        // User drew a digit at step 213; training then advances to step 290 while nothing asks for a new eval.
        const std::int64_t t_stroke = in.wall_now_ns + kNsPerSec;
        in.steady_now_ns += kNsPerSec;
        in.wall_now_ns = t_stroke;
        in.live_step = 213;
        in.in_flight_eval_requests.clear();
        evaluations->put(single_src->evaluation_catalog, full_packet('e', 213), 213);
        evaluations->put(reply_src->evaluation_catalog, evaluation_packet('f', 213, false, {"reply"}), 213);
        in.live_views = {
            ObservedLiveView{single_wire, 1, 213, 0, std::nullopt},
            ObservedLiveView{reply_wire, 1, 213, 0, std::nullopt},
            ObservedLiveView{"conv1.filters", 213, 213, 0, std::nullopt},
        };
        host.sync(in);

        in.steady_now_ns += 5 * kNsPerSec;
        in.wall_now_ns = t_stroke + 5 * kNsPerSec;
        in.live_step = 290;
        in.live_views[2].step = 290;
        in.live_views[2].updates = 290;
        host.sync(in);

        for (const char* panel_id : {"draw_pad", "conv_layers", "dense_layers", "evidence"}) {
            const auto pf = query_panel_header_freshness(panel_id);
            REQUIRE(pf.has_value());
            CHECK_FALSE(pf->is_behind);
            CHECK(pf->step_text == "step 213");
            CHECK(pf->age_text.empty());
        }
        {
            const auto pool_f = query_panel_header_freshness("pool_inspector");
            REQUIRE(pool_f.has_value());
            CHECK_FALSE(pool_f->is_behind);
            CHECK(pool_f->step_text == "step 290");
            CHECK(pool_f->age_text.empty());
        }

        // Verify conv1.filters kept cadence 1 across the 77-update burst: if conv1.filters stalls at 290
        // while run_step reaches 293 (gap 3 > 2), pool_inspector turns behind immediately!
        in.wall_now_ns = t_stroke + 6 * kNsPerSec;
        in.live_step = 293;
        host.sync(in);
        CHECK(query_panel_header_freshness("pool_inspector")->is_behind);
        CHECK(query_panel_header_freshness("pool_inspector")->step_text == "step 290");

        // Restore conv1.filters to caught-up step 290 before testing stalled on-demand run.eval.
        in.wall_now_ns = t_stroke + 5 * kNsPerSec;
        in.live_step = 290;
        host.sync(in);
        CHECK_FALSE(query_panel_header_freshness("pool_inspector")->is_behind);

        // Now user submits a new stroke run.eval (request 77) at step 290 that stalls unanswered past step 293.
        in.in_flight_eval_requests = {{single_lane, {77u, std::nullopt, false, true, true}}};
        host.sync(in);
        CHECK_FALSE(query_panel_header_freshness("draw_pad")->is_behind);

        in.live_step = 292;
        in.live_views[2].step = 292;
        in.live_views[2].updates = 292;
        host.sync(in);
        CHECK_FALSE(query_panel_header_freshness("draw_pad")->is_behind);  // 292 - 290 = 2 <= 2

        in.steady_now_ns += 2 * kNsPerSec;
        in.wall_now_ns = t_stroke + 7 * kNsPerSec;
        in.live_step = 293;
        in.live_views[2].step = 293;
        in.live_views[2].updates = 293;
        host.sync(in);
        {
            const auto stalled_draw = query_panel_header_freshness("draw_pad");
            REQUIRE(stalled_draw.has_value());
            CHECK(stalled_draw->is_behind);
            CHECK(stalled_draw->step_text == "step 213");
            CHECK(stalled_draw->age_text == "updated 7 s ago");
        }

        // Reply arrives at step 293: behind clears immediately.
        in.in_flight_eval_requests.clear();
        in.live_views[0].step = 293;
        in.live_views[0].updates = 2;
        evaluations->put(single_src->evaluation_catalog, full_packet('a', 293), 293);
        host.sync(in);
        {
            const auto recovered_draw = query_panel_header_freshness("draw_pad");
            REQUIRE(recovered_draw.has_value());
            CHECK_FALSE(recovered_draw->is_behind);
            CHECK(recovered_draw->step_text == "step 293");
            CHECK(recovered_draw->age_text.empty());
        }

        // The public view and raw owned view can advance before the pen accepts a role.
        host.reset();
        session->history().select_run("owned-freshness");
        in.managed_run_id.clear();
        in.managed_run_state.clear();
        in.live_views = {ObservedLiveView{"eval.single.input", 1, 8, 0, std::nullopt}};
        in.live_step = 7;
        evaluations->views.clear();
        const std::string full = single_src->evaluation_catalog;
        const std::string scores = reply_src->evaluation_catalog;
        const auto step7 = full_packet('a', 7);
        const auto reply7 = evaluation_packet('b', 7, false, {"reply"});
        auto& history = session->history();
        history.append_view("live:conv1.filters", 9, step7);
        history.append_view("live:eval.single.input", 9, step7);
        history.append_view(scores, 7, reply7);
        const auto kept = history.kept_steps();
        REQUIRE_FALSE(kept.empty());
        REQUIRE(kept.back() == 9);
        host.sync(in);
        CHECK_FALSE(host.panel_header_freshness("draw_pad"));

        // Owned catalog payload is a fallback only when its role can be read.
        evaluations->put(full, evaluation_packet('c', 8, true, {"output"}), 8);
        host.sync(in);
        CHECK_FALSE(host.panel_header_freshness("draw_pad"));
        evaluations->views.clear();
        history.append_view(full, 7, step7);
        host.sync(in);
        REQUIRE(host.panel_header_freshness("draw_pad"));
        CHECK(host.panel_header_freshness("draw_pad")->step_text == "step 7");
        evaluations->put(full, step7, 9); // The packed role is still from checkpoint 7.
        host.sync(in);
        REQUIRE(host.panel_header_freshness("draw_pad"));
        CHECK(host.panel_header_freshness("draw_pad")->step_text == "step 7");

        using Accepted = caliper_builder::AcceptedEvaluations;
        Accepted accepted{{full, 64, 0}, {scores, 64, 0}, {}};
        Accepted::Record first{7, 7, std::string(32, 'a'), std::string(32, 'b'), step7, reply7};
        auto current = std::make_shared<const Accepted::Selection>(Accepted::Selection{full, scores, first});
        REQUIRE(accepted.claim(history, history.run(), current));
        evaluations->put(full, full_packet('d', 8), 8); // this packet is not accepted
        in.in_flight_eval_requests = {{single_lane, {91u, 7, false, true, false}}};
        host.sync(in);
        CHECK_FALSE(host.panel_header_freshness("draw_pad")->is_behind);
        CHECK(host.heartbeat().step == 9);

        in.live_views[0] = ObservedLiveView{"eval.single.input", 2, 10, 0, std::nullopt};
        history.append_view("live:eval.single.input", 10, step7);
        in.wall_now_ns += 3 * kNsPerSec;
        in.live_step = 9;
        host.sync(in);
        CHECK_FALSE(host.panel_header_freshness("draw_pad")->is_behind);
        in.live_step = 10;
        host.sync(in);
        CHECK(host.heartbeat().step == 9);
        const auto behind = host.panel_header_freshness("draw_pad");
        REQUIRE(behind);
        CHECK(behind->is_behind);
        CHECK(behind->step_text == "step 7");
        CHECK(behind->age_text == "updated 3 s ago");

        auto next = first;
        next.full_step = next.scores_step = 8;
        next.full_id = next.scores_id = std::string(32, 'e');
        next.full = full_packet('e', 8);
        next.scores = {};
        current = std::make_shared<const Accepted::Selection>(Accepted::Selection{full, scores, next});
        accepted.accept(history, history.run(), next, current, true);
        host.sync(in);
        const auto advanced = host.panel_header_freshness("draw_pad");
        REQUIRE(advanced);
        CHECK(advanced->step_text == "step 8");
        CHECK(advanced->age_text == "updated 0 s ago");
        in.live_step.reset();
        host.sync(in);
        CHECK_FALSE(host.panel_header_freshness("draw_pad")->is_behind);
        in.live_step = 10;
        in.live_run_state = "paused";
        host.sync(in);
        CHECK_FALSE(host.panel_header_freshness("draw_pad")->is_behind);
        in.live_run_state = "running";
        in.in_flight_eval_requests.clear();
        host.sync(in);
        CHECK_FALSE(host.panel_header_freshness("draw_pad")->is_behind);
        REQUIRE(host.panel_header_freshness("pool_inspector"));
        CHECK(host.panel_header_freshness("pool_inspector")->step_text == "step 9");

        current = std::make_shared<const Accepted::Selection>(Accepted::Selection{full, scores, std::nullopt});
        REQUIRE(accepted.claim(history, history.run(), current));
        host.sync(in);
        CHECK_FALSE(host.panel_header_freshness("draw_pad"));
    }

    host.reset();
    session.reset();
    std::error_code ec;
    fs::remove_all(ws, ec);
}

// ---- 3. Tab Activity and Lost Snapshots -------------------------------------

TEST_CASE("alive tab activity: unread dots, focus clearing, and persistent #351 snapshot loss") {
    TabActivityTracker tracker;
    tracker.set_active_tab("tab_sep");
    tracker.bind_tab_sources("tab_sep", {"live:embeddings"});
    tracker.bind_tab_sources("tab_occ", {"live:occlusion_map"});
    tracker.bind_tab_sources("tab_str", {"live:stroke_grid"});

    // Baseline revisions must NOT trigger unread dots.
    tracker.observe_source_revision("live:embeddings", 1);
    tracker.observe_source_revision("live:occlusion_map", 1);
    tracker.observe_source_revision("live:stroke_grid", 1);
    CHECK_FALSE(tracker.mark_for("tab_sep").has_unread_data);
    CHECK_FALSE(tracker.mark_for("tab_occ").has_unread_data);
    CHECK_FALSE(tracker.mark_for("tab_str").has_unread_data);

    // Active tab source advance never sets unread dot.
    tracker.observe_source_revision("live:embeddings", 5);
    CHECK_FALSE(tracker.mark_for("tab_sep").has_unread_data);

    // Hidden tab source advance sets unread dot.
    tracker.observe_source_revision("live:occlusion_map", 4);
    CHECK(tracker.mark_for("tab_occ").has_unread_data);
    CHECK_FALSE(tracker.mark_for("tab_occ").is_active);

    // Focusing hidden tab clears unread dot immediately.
    tracker.set_active_tab("tab_occ");
    CHECK(tracker.mark_for("tab_occ").is_active);
    CHECK_FALSE(tracker.mark_for("tab_occ").has_unread_data);

    // #351 SnapshotLoss on a bound source formats with humanized name and step (never raw live: or seq N)
    // and persists across tab switches.
    caliper_live::SnapshotLoss loss{};
    loss.sub = 2;
    loss.seq = 42;
    tracker.observe_source_loss(loss_report_from_snapshot_loss("live:stroke_grid", loss, 0, 142));

    TabMark str_mark = tracker.mark_for("tab_str");
    CHECK(str_mark.has_snapshot_loss);
    CHECK(str_mark.lost_events == 1);
    CHECK(str_mark.loss_tooltip == "Snapshots lost on Stroke Grid at step 142");
    CHECK(str_mark.loss_tooltip.find("seq ") == std::string::npos);
    CHECK(str_mark.loss_tooltip.find("live:") == std::string::npos);
    tracker.observe_source_loss(loss_report_from_snapshot_loss("live:stroke_grid", loss, 0, 143));
    CHECK(tracker.mark_for("tab_str").lost_events == 1);
    CHECK(tracker.mark_for("tab_str").loss_tooltip == str_mark.loss_tooltip);

    // Switching focus to tab_str and back away must NOT clear snapshot loss.
    tracker.set_active_tab("tab_str");
    CHECK(tracker.mark_for("tab_str").has_snapshot_loss);
    tracker.set_active_tab("tab_sep");
    CHECK(tracker.mark_for("tab_str").has_snapshot_loss);

    // Explicit dropped_count + step formats honestly without seq N or live:.
    SourceLossReport drop_rep;
    drop_rep.source_key = "live:occlusion_map";
    drop_rep.dropped_count = 3;
    drop_rep.loss_seq = 9;
    drop_rep.at_step = 148;
    tracker.observe_source_loss(drop_rep);
    CHECK(tracker.mark_for("tab_occ").has_snapshot_loss);
    CHECK(tracker.mark_for("tab_occ").lost_events == 3);
    CHECK(tracker.mark_for("tab_occ").loss_tooltip == "3 snapshots lost on Occlusion Map (step 148)");

    // Singular dropped_count without step, and bare loss without count or step.
    TabActivityTracker fmt_tracker;
    fmt_tracker.bind_tab_sources("t1", {"live:probe_grid"});
    fmt_tracker.bind_tab_sources("t2", {"live:stroke_grid"});
    fmt_tracker.observe_source_loss(loss_report_from_snapshot_loss("live:probe_grid", loss, 1));
    CHECK(fmt_tracker.mark_for("t1").loss_tooltip == "1 snapshot lost on Probe Grid");
    fmt_tracker.observe_source_loss(loss_report_from_snapshot_loss("live:stroke_grid", loss));
    CHECK(fmt_tracker.mark_for("t2").loss_tooltip == "Snapshots lost on Stroke Grid");

    // New run epoch clears unread state and snapshot loss flags.
    tracker.reset_run_epoch();
    CHECK_FALSE(tracker.mark_for("tab_str").has_snapshot_loss);
    CHECK_FALSE(tracker.mark_for("tab_occ").has_snapshot_loss);
    CHECK(tracker.mark_for("tab_str").loss_tooltip.empty());

    // Rebinding tab sources prunes unbound loss entries and recomputes unread state.
    tracker.set_active_tab("tab_sep");
    tracker.bind_tab_sources("tab_occ", {"live:occlusion_map", "live:aux_map"});
    tracker.observe_source_revision("live:occlusion_map", 1);
    tracker.observe_source_revision("live:aux_map", 1);
    tracker.observe_source_revision("live:occlusion_map", 7);

    SourceLossReport rebind_loss;
    rebind_loss.source_key = "live:occlusion_map";
    rebind_loss.loss_seq = 55;
    rebind_loss.dropped_count = 2;
    tracker.observe_source_loss(rebind_loss);
    REQUIRE(tracker.mark_for("tab_occ").has_unread_data);
    REQUIRE(tracker.mark_for("tab_occ").has_snapshot_loss);

    // Drop live:occlusion_map and keep only untouched live:aux_map -> both unread and loss clear.
    tracker.bind_tab_sources("tab_occ", {"live:aux_map"});
    const TabMark rebound = tracker.mark_for("tab_occ");
    CHECK_FALSE(rebound.has_unread_data);
    CHECK_FALSE(rebound.has_snapshot_loss);
    CHECK(rebound.lost_events == 0);
    CHECK(rebound.loss_tooltip.empty());
}

// ---- 4. Run Sparkline (Real MetricsStore DuckDB + Min-Max + NaN Gaps) -------

TEST_CASE("alive run sparkline: queries real MetricsStore DuckDB, preserves spikes, and breaks on NaN") {
    caliper_host::MetricsStore store;
    REQUIRE(store.open(":memory:"));

    const std::uint64_t run_id = store.begin_run("mnist", "run-spark-1");
    REQUIRE(run_id != 0);
    for (int s = 1; s <= 120; ++s) {
        store.scalar(run_id, "accuracy", s, 0.5 + 0.004 * s);
        store.scalar(run_id, "val/loss", s, 0.9 - 0.002 * s);
        const double train_loss = (s == 120) ? 0.184 : (1.5 - 0.01 * s);
        store.scalar(run_id, "train/loss", s, train_loss);
    }

    const SparklineModel from_id = build_run_sparkline_from_store(store, run_id, 64);
    CHECK(from_id.has_data);
    CHECK(from_id.tag == "train/loss");
    CHECK(from_id.latest_step == 120);
    CHECK(from_id.latest_value == doctest::Approx(0.184f));
    CHECK(from_id.readout_text == "Loss 0.184");
    CHECK(from_id.tooltip_text.find("train/loss") != std::string::npos);

    const SparklineModel from_name = build_run_sparkline_from_store(store, "run-spark-1", 64);
    CHECK(from_name.has_data);
    CHECK(from_name.readout_text == "Loss 0.184");
    store.close();

    // Min-max downsampling preserves isolated spikes inside wide series.
    std::vector<LossSample> wide;
    wide.reserve(512);
    for (int s = 0; s < 512; ++s) {
        float v = 1.0f;
        if (s == 251) v = 9.5f;   // narrow spike
        if (s == 310) v = 0.05f;  // narrow trough
        wide.push_back(LossSample{s, v});
    }
    const SparklineModel down = build_run_sparkline("train/loss", wide, 32);
    REQUIRE(down.has_data);
    bool saw_spike = false;
    bool saw_trough = false;
    for (const SparklineVertex& v : down.vertices) {
        if (v.step == 251 && v.value == doctest::Approx(9.5f)) {
            saw_spike = true;
            CHECK(v.norm_y == doctest::Approx(1.0f));
        }
        if (v.step == 310 && v.value == doctest::Approx(0.05f)) {
            saw_trough = true;
            CHECK(v.norm_y == doctest::Approx(0.0f));
        }
    }
    CHECK(saw_spike);
    CHECK(saw_trough);

    // NaN gaps emit segment_break = true (raw mode).
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<LossSample> gapped = {
        {1, 1.0f}, {2, 0.8f}, {3, qnan}, {4, qnan}, {5, 0.6f}, {6, 0.4f},
    };
    const SparklineModel raw_gap = build_run_sparkline("loss", gapped, 32);
    REQUIRE(raw_gap.vertices.size() == 4);
    CHECK_FALSE(raw_gap.vertices[0].segment_break);
    CHECK_FALSE(raw_gap.vertices[1].segment_break);
    CHECK(raw_gap.vertices[2].step == 5);
    CHECK(raw_gap.vertices[2].segment_break);
    CHECK_FALSE(raw_gap.vertices[3].segment_break);

    // NaN gaps also break segments when downsampling (count > max_columns).
    std::vector<LossSample> wide_gap;
    for (int s = 0; s < 100; ++s) {
        wide_gap.push_back(LossSample{s, (s >= 45 && s <= 55) ? qnan : (1.0f - 0.005f * s)});
    }
    const SparklineModel ds_gap = build_run_sparkline("loss", wide_gap, 20);
    int break_count = 0;
    for (const SparklineVertex& v : ds_gap.vertices) {
        if (v.segment_break) ++break_count;
    }
    CHECK(break_count >= 1);

    // Downsampling final bucket with spike, trough, and intermediate last sample preserves exact terminal vertex.
    std::vector<LossSample> tail_series;
    tail_series.reserve(40);
    for (int s = 0; s < 35; ++s) {
        tail_series.push_back(LossSample{s, 2.0f});
    }
    // Final bucket (count=40, max_columns=8 -> bucket 7 spans indices [35, 40)):
    // high spike (35), low trough (36), intermediate values, ending at step 39 with value 1.25f.
    tail_series.push_back(LossSample{35, 9.0f});
    tail_series.push_back(LossSample{36, 0.1f});
    tail_series.push_back(LossSample{37, 2.5f});
    tail_series.push_back(LossSample{38, 1.8f});
    tail_series.push_back(LossSample{39, 1.25f});
    const SparklineModel tail_ds = build_run_sparkline("train/loss", tail_series, 8);
    REQUIRE(tail_ds.has_data);
    REQUIRE_FALSE(tail_ds.vertices.empty());
    CHECK(tail_ds.latest_step == 39);
    CHECK(tail_ds.latest_value == doctest::Approx(1.25f));
    CHECK(tail_ds.vertices.back().step == tail_ds.latest_step);
    CHECK(tail_ds.vertices.back().value == doctest::Approx(tail_ds.latest_value));
    CHECK_FALSE(tail_ds.vertices.back().segment_break);

    // If a NaN sits between the last bucket extremum and the final finite sample, terminal vertex breaks segment.
    std::vector<LossSample> tail_nan_series = tail_series;
    tail_nan_series[38].value = qnan;
    const SparklineModel tail_nan_ds = build_run_sparkline("train/loss", tail_nan_series, 8);
    REQUIRE(tail_nan_ds.has_data);
    REQUIRE_FALSE(tail_nan_ds.vertices.empty());
    CHECK(tail_nan_ds.vertices.back().step == 39);
    CHECK(tail_nan_ds.vertices.back().value == doctest::Approx(1.25f));
    CHECK(tail_nan_ds.vertices.back().segment_break);
}

// ---- 5. Agent Presence ------------------------------------------------------

TEST_CASE("alive agent presence: strict priority across PendingApproval, ChatItem, and ChatHeader") {
    using caliper_builder::CommandOrigin;
    using caliper_builder::PendingApproval;
    using caliper_host::ChatHeader;
    using caliper_host::ChatItem;

    ChatHeader hdr;
    hdr.agent = "Caliper Builder";
    hdr.state = "no_agent";
    auto snap = summarize_agent_presence(hdr, {});
    CHECK(snap.kind == AgentActivityKind::none);
    CHECK(snap.text.empty());

    hdr.state = "ready";
    snap = summarize_agent_presence(hdr, {});
    CHECK(snap.kind == AgentActivityKind::idle);
    CHECK(snap.text == "Agent idle");
    CHECK_FALSE(snap.active);

    // Active tool call while running uses plain English (never raw command IDs).
    hdr.state = "running";
    std::vector<ChatItem> items;
    ChatItem tool;
    tool.kind = ChatItem::Kind::tool;
    tool.command = "panel.patch";
    tool.tool.status = "in_progress";
    items.push_back(tool);
    snap = summarize_agent_presence(hdr, items);
    CHECK(snap.kind == AgentActivityKind::running_command);
    CHECK(snap.text == "Editing the instrument");
    CHECK(snap.active);

    // Pending approval from CommandOrigin::ui is ignored; agent origin takes priority #1 over active tool!
    PendingApproval ui_pa;
    ui_pa.invocation.name = "run.stop";
    ui_pa.invocation.origin = CommandOrigin::ui;
    snap = summarize_agent_presence(hdr, items, {ui_pa});
    CHECK(snap.kind == AgentActivityKind::running_command);

    PendingApproval agent_pa;
    agent_pa.invocation.name = "run.start";
    agent_pa.invocation.origin = CommandOrigin::agent;
    snap = summarize_agent_presence(hdr, items, {ui_pa, agent_pa});
    CHECK(snap.kind == AgentActivityKind::waiting_approval);
    CHECK(snap.text == "Waiting for approval to start a run");
    CHECK(snap.attention_needed);

    // Unanswered permission ChatItem also triggers waiting_approval in plain words.
    ChatItem perm;
    perm.kind = ChatItem::Kind::permission;
    perm.tool.title = "shell.exec";
    perm.tool.kind = "execute";
    items.push_back(perm);
    snap = summarize_agent_presence(hdr, items);
    CHECK(snap.kind == AgentActivityKind::waiting_approval);
    CHECK(snap.text == "Waiting for approval to run a command");

    // Plain-word mapper covers every Caliper command family and ACP tool kind without echoing raw IDs.
    CHECK(describe_agent_action_plain("panel.patch", "", false) == "Editing the instrument");
    CHECK(describe_agent_action_plain("layout.place", "", true) == "Waiting for approval to edit the instrument");
    CHECK(describe_agent_action_plain("run.start", "", false) == "Starting a run");
    CHECK(describe_agent_action_plain("run.fork", "", true) == "Waiting for approval to start a run");
    CHECK(describe_agent_action_plain("run.pause", "", false) == "Pausing the run");
    CHECK(describe_agent_action_plain("run.pause", "", true) == "Waiting for approval to pause the run");
    CHECK(describe_agent_action_plain("run.stop", "", false) == "Stopping the run");
    CHECK(describe_agent_action_plain("app.stop_instrument", "", true) == "Waiting for approval to stop the run");
    CHECK(describe_agent_action_plain("run.set_param", "", false) == "Adjusting run controls");
    CHECK(describe_agent_action_plain("run.action", "", true) == "Waiting for approval to adjust run controls");
    CHECK(describe_agent_action_plain("program.patch", "", false) == "Editing instrument pieces");
    CHECK(describe_agent_action_plain("piece.save", "", true) == "Waiting for approval to edit instrument pieces");
    CHECK(describe_agent_action_plain("instrument.save", "", false) == "Saving the instrument");
    CHECK(describe_agent_action_plain("instrument.rename", "", true) == "Waiting for approval to save the instrument");
    CHECK(describe_agent_action_plain("blueprint.open", "", false) == "Opening an instrument");
    CHECK(describe_agent_action_plain("app.launch", "", true) == "Waiting for approval to open an instrument");
    CHECK(describe_agent_action_plain("run.eval", "", false) == "Running model checks");
    CHECK(describe_agent_action_plain("trace.run", "", true) == "Waiting for approval to run model checks");
    CHECK(describe_agent_action_plain("intervene.set", "", false) == "Running model checks");
    CHECK(describe_agent_action_plain("data.import", "", false) == "Loading workspace data");
    CHECK(describe_agent_action_plain("loader.run", "", true) == "Waiting for approval to load workspace data");
    CHECK(describe_agent_action_plain("catalog.list", "", false) == "Inspecting the instrument");
    CHECK(describe_agent_action_plain("cursor.get", "", true) == "Waiting for approval to inspect the instrument");
    CHECK(describe_agent_action_plain("cursor.set", "", false) == "Updating the view");
    CHECK(describe_agent_action_plain("history.undo", "", true) == "Waiting for approval to update the view");
    CHECK(describe_agent_action_plain("anything", "edit", false) == "Editing files");
    CHECK(describe_agent_action_plain("anything", "delete", true) == "Waiting for approval to edit files");
    CHECK(describe_agent_action_plain("anything", "read", false) == "Reading files");
    CHECK(describe_agent_action_plain("anything", "search", true) == "Waiting for approval to read files");
    CHECK(describe_agent_action_plain("rm -rf /tmp/x", "execute", false) == "Running a command");
    CHECK(describe_agent_action_plain("rm -rf /tmp/x", "execute", true) == "Waiting for approval to run a command");
    CHECK(describe_agent_action_plain("plan", "think", false) == "Thinking");
    CHECK(describe_agent_action_plain("custom.dotted_id", "", false) == "Working");
    CHECK(describe_agent_action_plain("custom.dotted_id", "", true) == "Waiting for approval");

    // Once answered, falls back to active tool; once tool completes, thought / agent rows govern.
    items.back().answer = "allow";
    items[0].tool.status = "completed";
    ChatItem thought;
    thought.kind = ChatItem::Kind::thought;
    items.push_back(thought);
    snap = summarize_agent_presence(hdr, items);
    CHECK(snap.kind == AgentActivityKind::thinking);
    CHECK(snap.text == "Thinking");

    ChatItem reply;
    reply.kind = ChatItem::Kind::agent;
    items.push_back(reply);
    snap = summarize_agent_presence(hdr, items);
    CHECK(snap.kind == AgentActivityKind::writing_reply);
    CHECK(snap.text == "Writing reply");

    // Stop item closes prior open turn items.
    ChatItem stop_item;
    stop_item.kind = ChatItem::Kind::stop;
    items.push_back(stop_item);
    snap = summarize_agent_presence(hdr, items);
    CHECK(snap.kind == AgentActivityKind::working);

    // Stalled overrides active turn items (except unanswered approval).
    hdr.stalled = true;
    snap = summarize_agent_presence(hdr, items);
    CHECK(snap.kind == AgentActivityKind::stalled);
    CHECK(snap.text == "Agent stalled");

    hdr.stalled = false;
    hdr.state = "needs_login";
    CHECK(summarize_agent_presence(hdr, {}).text == "Agent needs login");
    hdr.state = "exited";
    CHECK(summarize_agent_presence(hdr, {}).text == "Agent exited");
    hdr.state = "failed";
    CHECK(summarize_agent_presence(hdr, {}).text == "Agent failed");
}

// ---- 6. Connection Pill -----------------------------------------------------

TEST_CASE("alive connection pill: starting state, GB10 live/reconnecting with host:port, and Mac Metal local") {
    // Endpoint host:port extractor strips scheme, path, query token, and userinfo.
    CHECK(extract_endpoint_host_port("ws://100.64.0.12:8765/live?token=secret") == "100.64.0.12:8765");
    CHECK(extract_endpoint_host_port("wss://spark.tailnet:8765/stream?t=1") == "spark.tailnet:8765");
    CHECK(extract_endpoint_host_port("http://127.0.0.1:8080/api") == "127.0.0.1:8080");
    CHECK(extract_endpoint_host_port("https://user:pass@host.example:443/v3") == "host.example:443");
    CHECK(extract_endpoint_host_port("[::1]:8765/live?token=abc") == "[::1]:8765");
    CHECK(extract_endpoint_host_port("100.64.0.12:8765") == "100.64.0.12:8765");

    // Local Mac starting never displays "offline".
    ConnectionInput mac_start;
    mac_start.device_name = "Apple M4 Max";
    mac_start.backend_name = "Metal";
    mac_start.is_local_managed_run = true;
    mac_start.producer_alive = false;
    mac_start.starting = true;
    mac_start.on_apple_host = true;
    auto pill = evaluate_connection_pill(mac_start);
    CHECK(pill.state == ConnectionRouteState::starting);
    CHECK(pill.route_short == "starting");
    CHECK(pill.text == "Mac \xC2\xB7 Metal \xC2\xB7 starting");

    ConnectionInput gb10;
    gb10.device_name = "NVIDIA GB10";
    gb10.backend_name = "CUDA";
    gb10.attached = true;
    gb10.is_network_stream = true;
    gb10.producer_alive = false;
    gb10.starting = true;
    gb10.endpoint = "ws://100.64.0.12:8765/stream?token=xyz";
    gb10.on_apple_host = false;
    pill = evaluate_connection_pill(gb10);
    CHECK(pill.state == ConnectionRouteState::starting);
    CHECK(pill.text == "GB10 \xC2\xB7 CUDA \xC2\xB7 starting");

    gb10.starting = false;
    gb10.producer_alive = true;
    pill = evaluate_connection_pill(gb10);
    CHECK(pill.state == ConnectionRouteState::live);
    CHECK(pill.text == "GB10 \xC2\xB7 CUDA \xC2\xB7 live");

    // Network drops while attached + pending -> keeps device & backend, tooltip shows host:port only.
    gb10.producer_alive = false;
    gb10.pending = true;
    pill = evaluate_connection_pill(gb10);
    CHECK(pill.state == ConnectionRouteState::reconnecting);
    CHECK(pill.text == "GB10 \xC2\xB7 CUDA \xC2\xB7 reconnecting\xE2\x80\xA6");
    CHECK(pill.tooltip == "Reconnecting to 100.64.0.12:8765");

    // Network ends cleanly -> ended.
    gb10.ended = true;
    pill = evaluate_connection_pill(gb10);
    CHECK(pill.state == ConnectionRouteState::ended);
    CHECK(pill.text == "GB10 \xC2\xB7 CUDA \xC2\xB7 ended");

    // Local Mac Metal via DeviceInfo adapter.
    caliper_host::DeviceInfo dev;
    dev.kind = CALIPER_DEV_METAL;
    dev.name = "Apple M4 Max";
    ConnectionInput local_in = connection_from_host_device(dev, true, false, true, true, false, false);
    local_in.on_apple_host = true;
    pill = evaluate_connection_pill(local_in);
    CHECK(pill.state == ConnectionRouteState::local);
    CHECK(pill.text == "Mac \xC2\xB7 Metal \xC2\xB7 local");

    // Dead producer with attached == true and pending == false must never display live/local teal;
    // when no endpoint is supplied, tooltip falls back cleanly to "Reconnecting".
    ConnectionInput net_dead;
    net_dead.device_name = "NVIDIA GB10";
    net_dead.backend_name = "CUDA";
    net_dead.attached = true;
    net_dead.is_network_stream = true;
    net_dead.producer_alive = false;
    net_dead.pending = false;
    net_dead.ended = false;
    net_dead.on_apple_host = false;
    pill = evaluate_connection_pill(net_dead);
    CHECK(pill.state == ConnectionRouteState::reconnecting);
    CHECK(pill.route_short == "reconnecting\xE2\x80\xA6");
    CHECK(pill.text == "GB10 \xC2\xB7 CUDA \xC2\xB7 reconnecting\xE2\x80\xA6");
    CHECK(pill.tooltip == "Reconnecting");

    ConnectionInput local_dead = local_in;
    local_dead.attached = true;
    local_dead.producer_alive = false;
    local_dead.pending = false;
    local_dead.ended = false;
    pill = evaluate_connection_pill(local_dead);
    CHECK(pill.state == ConnectionRouteState::disconnected);
    CHECK(pill.route_short == "offline");
    CHECK(pill.text == "Mac \xC2\xB7 Metal \xC2\xB7 offline");

    // Remote stream with unknown producer hardware omits device/backend without substituting
    // local viewer hardware or fabricating Remote / Stream / Host / CPU labels.
    auto check_remote_unknown_clean = [](const ConnectionPillModel& model) {
        CHECK(model.device_short.empty());
        CHECK(model.backend_short.empty());
        for (const std::string* field : {&model.text, &model.tooltip}) {
            CHECK(field->find("Mac") == std::string::npos);
            CHECK(field->find("Metal") == std::string::npos);
            CHECK(field->find("Host") == std::string::npos);
            CHECK(field->find("CPU") == std::string::npos);
            CHECK(field->find("Remote") == std::string::npos);
            CHECK(field->find("Stream") == std::string::npos);
            CHECK(field->find("token") == std::string::npos);
        }
    };

    ConnectionInput remote_unknown;
    remote_unknown.attached = true;
    remote_unknown.is_network_stream = true;
    remote_unknown.is_local_managed_run = false;
    remote_unknown.starting = true;
    remote_unknown.pending = true;
    remote_unknown.producer_alive = false;
    remote_unknown.endpoint = "ws://100.64.0.12:8765/v3/stream?token=secret_remote_tok";
    remote_unknown.on_apple_host = true;
    pill = evaluate_connection_pill(remote_unknown);
    CHECK(pill.state == ConnectionRouteState::starting);
    CHECK(pill.text == "starting");
    CHECK(pill.tooltip == "starting remote stream");
    check_remote_unknown_clean(pill);

    remote_unknown.starting = false;
    remote_unknown.pending = false;
    remote_unknown.producer_alive = true;
    pill = evaluate_connection_pill(remote_unknown);
    CHECK(pill.state == ConnectionRouteState::live);
    CHECK(pill.text == "live");
    CHECK(pill.tooltip == "remote live stream");
    check_remote_unknown_clean(pill);

    remote_unknown.producer_alive = false;
    remote_unknown.pending = true;
    pill = evaluate_connection_pill(remote_unknown);
    CHECK(pill.state == ConnectionRouteState::reconnecting);
    CHECK(pill.text == "reconnecting\xE2\x80\xA6");
    CHECK(pill.tooltip == "Reconnecting to 100.64.0.12:8765");
    check_remote_unknown_clean(pill);

    ConnectionInput remote_reconn_no_endpoint = remote_unknown;
    remote_reconn_no_endpoint.endpoint.clear();
    pill = evaluate_connection_pill(remote_reconn_no_endpoint);
    CHECK(pill.state == ConnectionRouteState::reconnecting);
    CHECK(pill.text == "reconnecting\xE2\x80\xA6");
    CHECK(pill.tooltip == "Reconnecting");
    check_remote_unknown_clean(pill);

    remote_unknown.pending = false;
    remote_unknown.ended = true;
    pill = evaluate_connection_pill(remote_unknown);
    CHECK(pill.state == ConnectionRouteState::ended);
    CHECK(pill.text == "ended");
    CHECK(pill.tooltip == "remote stream ended");
    check_remote_unknown_clean(pill);

    remote_unknown.problem = "closed by peer";
    pill = evaluate_connection_pill(remote_unknown);
    CHECK(pill.state == ConnectionRouteState::ended);
    CHECK(pill.text == "ended");
    CHECK(pill.tooltip == "remote stream ended: closed by peer");
    check_remote_unknown_clean(pill);

    remote_unknown.attached = false;
    remote_unknown.ended = false;
    remote_unknown.problem.clear();
    pill = evaluate_connection_pill(remote_unknown);
    CHECK(pill.state == ConnectionRouteState::disconnected);
    CHECK(pill.text == "offline");
    CHECK(pill.tooltip == "disconnected");
    check_remote_unknown_clean(pill);

    remote_unknown.problem = "connection refused";
    pill = evaluate_connection_pill(remote_unknown);
    CHECK(pill.state == ConnectionRouteState::disconnected);
    CHECK(pill.text == "offline");
    CHECK(pill.tooltip == "disconnected: connection refused");
    check_remote_unknown_clean(pill);

    ConnectionInput remote_unknown_non_apple = remote_unknown;
    remote_unknown_non_apple.on_apple_host = false;
    remote_unknown_non_apple.attached = true;
    remote_unknown_non_apple.producer_alive = true;
    remote_unknown_non_apple.problem.clear();
    pill = evaluate_connection_pill(remote_unknown_non_apple);
    CHECK(pill.state == ConnectionRouteState::live);
    CHECK(pill.text == "live");
    CHECK(pill.tooltip == "remote live stream");
    check_remote_unknown_clean(pill);
}

// ---- 7. Launch Log + Real Python Subprocess Integration ---------------------

TEST_CASE("alive launch log: M27 TSV parsing, incremental file polling, Details toggle, and Python _launch_stages") {
    const fs::path tmp = fresh_test_dir("launch-log");

    // Test incremental polling including an incomplete line without newline.
    const fs::path poll_file = tmp / "incremental.tsv";
    LaunchLog poll_log;
    poll_log.note_launch_started(10'000'000'000LL, "MPS");
    CHECK_FALSE(poll_log.details_open());
    poll_log.toggle_details();
    CHECK(poll_log.details_open());
    poll_log.toggle_details();
    CHECK_FALSE(poll_log.details_open());

    write_bytes(poll_file,
                "launch.python\tready\t10000000000\t10150000000\t-1\t100\t1\n"
                "launch.torch_import.begin\tfirst_launch=1\t10150000000\t10150000000");  // partial line!
    CHECK(poll_log.poll_load_log_file(poll_file.u8string()) == 1);
    CHECK(poll_log.stage(LaunchStageKey::python).state == LaunchStageState::done);
    CHECK(poll_log.stage(LaunchStageKey::pytorch_import).state == LaunchStageState::pending);

    append_bytes(poll_file, "\t-1\t100\t1\n");
    CHECK(poll_log.poll_load_log_file(poll_file.u8string()) == 1);
    CHECK(poll_log.first_launch_scan_active());
    CHECK(poll_log.should_show_content_bar());
    CHECK(poll_log.one_line_summary(14'950'000'000LL) ==
          "macOS is verifying PyTorch (first launch only) \xC2\xB7 4.8 s");

    // Append the remaining launch stages through the first checkpoint.
    append_bytes(poll_file,
                 "launch.torch_import\tfirst_launch=1\t10150000000\t14950000000\t-1\t100\t1\n"
                 "run.warmup\tmps\t14950000000\t15550000000\t-1\t100\t1\n"
                 "run.compile\tmnist_probe\t15550000000\t15800000000\t-1\t100\t1\n"
                 "run.install\tmnist_probe\t15800000000\t16050000000\t-1\t100\t1\n"
                 "launch.first_step\tstep=1\t16050000000\t16250000000\t1\t100\t1\n");
    CHECK(poll_log.poll_load_log_file(poll_file.u8string()) == 5);
    CHECK_FALSE(poll_log.first_launch_scan_active());
    CHECK(poll_log.complete());
    // Event dismissal: Details was closed when first step arrived -> content bar dismissed immediately!
    CHECK(poll_log.has_launch());
    CHECK(poll_log.first_step_arrived());
    CHECK(poll_log.content_bar_dismissed());
    CHECK_FALSE(poll_log.should_show_content_bar());
    CHECK_FALSE(poll_log.should_show_details_dropdown());
    // Reopening from the status bar opens ONLY the floating drop-down, never re-inserts the content bar.
    poll_log.toggle_details();
    CHECK(poll_log.details_open());
    CHECK(poll_log.should_show_details_dropdown());
    CHECK_FALSE(poll_log.should_show_content_bar());
    poll_log.set_details_open(false);
    CHECK_FALSE(poll_log.should_show_details_dropdown());
    CHECK_FALSE(poll_log.should_show_content_bar());

    CHECK(poll_log.stage(LaunchStageKey::pytorch_import).label == "PyTorch import");
    CHECK(poll_log.stage(LaunchStageKey::pytorch_import).detail == "verified (first launch)");
    CHECK(poll_log.stage(LaunchStageKey::device_warmup).state == LaunchStageState::done);
    CHECK(poll_log.stage(LaunchStageKey::gpu_programs).state == LaunchStageState::done);
    CHECK(poll_log.stage(LaunchStageKey::gpu_programs).detail == "1 program");
    CHECK(poll_log.stage(LaunchStageKey::first_step).state == LaunchStageState::done);
    CHECK(poll_log.stage(LaunchStageKey::first_step).detail == "step 1");
    CHECK(poll_log.one_line_summary(16'250'000'000LL) == "First step ready \xC2\xB7 6.3 s");

    // Pre-attach 0 / N program status does not start GPU stage clock during PyTorch import.
    LaunchLog pre_gpu_log;
    pre_gpu_log.note_launch_started(10'000'000'000LL, "MPS");
    pre_gpu_log.set_gpu_program_counts(0, 12, 10'400'000'000LL);
    CHECK(pre_gpu_log.stage(LaunchStageKey::gpu_programs).state == LaunchStageState::pending);
    CHECK(pre_gpu_log.stage(LaunchStageKey::gpu_programs).start_ns == 0);
    CHECK(pre_gpu_log.stage(LaunchStageKey::gpu_programs).detail.empty());
    pre_gpu_log.ingest_tsv_line("launch.python\tready\t10000000000\t10500000000\t-1\t500\t1");
    pre_gpu_log.ingest_tsv_line("launch.torch_import\tfirst_launch=1\t10500000000\t22500000000\t-1\t500\t1");
    pre_gpu_log.ingest_tsv_line("launch.device_warmup\tmps\t22500000000\t27000000000\t-1\t500\t1");
    pre_gpu_log.ingest_tsv_line("run.compile\tprobe_0\t27000000000\t27050000000\t-1\t500\t1");
    pre_gpu_log.ingest_tsv_line("run.install\tprobe_0\t27000000000\t27100000000\t-1\t500\t1");
    pre_gpu_log.set_gpu_program_counts(12, 12, 27'100'000'000LL);
    CHECK(pre_gpu_log.stage(LaunchStageKey::gpu_programs).state == LaunchStageState::done);
    CHECK(pre_gpu_log.stage(LaunchStageKey::gpu_programs).elapsed_text() == "0.1 s");
    CHECK(pre_gpu_log.stage(LaunchStageKey::gpu_programs).detail == "12 programs");

    // Event dismissal when Details IS open at first step: stays open until user closes Details.
    LaunchLog open_log;
    open_log.note_launch_started(10'000'000'000LL, "MPS");
    open_log.set_gpu_program_counts(2, 4);
    CHECK(open_log.stage(LaunchStageKey::gpu_programs).detail == "2 / 4");
    open_log.set_gpu_program_counts(4, 4);
    CHECK(open_log.stage(LaunchStageKey::gpu_programs).detail == "4 programs");
    open_log.set_details_open(true);
    open_log.note_first_step_arrived(12'400'000'000LL);
    CHECK(open_log.first_step_arrived());
    CHECK(open_log.should_show_content_bar());
    CHECK(open_log.should_show_details_dropdown());
    open_log.set_details_open(false);
    CHECK(open_log.content_bar_dismissed());
    CHECK_FALSE(open_log.should_show_content_bar());
    CHECK_FALSE(open_log.should_show_details_dropdown());

#if !defined(_WIN32)
    // Real Python subprocess integration testing caliper._launch_stages end-to-end.
    const std::string py_exe = CALIPER_ALIVE_TEST_PYTHON;
    const std::string py_path = CALIPER_ALIVE_PYTHONPATH;
    if (!py_exe.empty() && fs::exists(fs::u8path(py_exe))) {
        const fs::path fake_site = tmp / "fake_site";
        const fs::path data_dir = tmp / "isolated_data_dir";
        const fs::path log1 = tmp / "py_launch1.tsv";
        const fs::path log2 = tmp / "py_launch2.tsv";

        write_bytes(fake_site / "torch" / "lib" / "libtorch_cpu.dylib", "fake-macho-v1");
        write_bytes(fake_site / "torch" / "__init__.py", "FAKE_TORCH = True\n");

        const std::string script =
            "import os, sys, time\n"
            "sys.path.insert(0, os.environ['ALIVE_TEST_FAKE_SITE'])\n"
            "import caliper._launch_stages as ls\n"
            "rec = ls.LaunchStageRecorder(platform_override='darwin')\n"
            "rec.record_python_ready()\n"
            "rec.install_torch_import_hook()\n"
            "import torch\n"
            "assert getattr(torch, 'FAKE_TORCH', False)\n"
            "with rec.device_warmup('mps'):\n"
            "    pass\n"
            "t_gpu = time.monotonic_ns()\n"
            "rec.record_gpu_programs_installed(3, t_gpu)\n"
            "rec.record_first_step(1, t_gpu)\n";

        // Launch 1: fresh CALIPER_DATA_DIR -> first_launch=1 and stamp created.
        const int rc1 = run_python_script(
            py_exe, script,
            {{"PYTHONPATH", py_path},
             {"ALIVE_TEST_FAKE_SITE", fake_site.u8string()},
             {"CALIPER_DATA_DIR", data_dir.u8string()},
             {"CALIPER_LOAD_LOG", log1.u8string()}});
        REQUIRE(rc1 == 0);
        REQUIRE(fs::exists(data_dir / "torch-verified.json"));

        // Verify active first-launch banner by feeding lines incrementally up to torch_import.begin.
        const std::string text1 = read_text(log1);
        std::istringstream ss1(text1);
        std::string line;
        LaunchLog host_log1;
        bool saw_first_launch_banner = false;
        while (std::getline(ss1, line)) {
            REQUIRE(host_log1.ingest_tsv_line(line));
            if (host_log1.first_launch_scan_active()) {
                const std::int64_t t_mid = host_log1.stage(LaunchStageKey::pytorch_import).start_ns + 4'800'000'000LL;
                CHECK(host_log1.one_line_summary(t_mid).find("macOS is verifying PyTorch (first launch only)") !=
                      std::string::npos);
                saw_first_launch_banner = true;
            }
        }
        CHECK(saw_first_launch_banner);
        CHECK(host_log1.complete());
        CHECK(host_log1.stage(LaunchStageKey::gpu_programs).detail == "3 programs");

        // Launch 2: same inode + existing verification stamp -> first_launch=0 -> "PyTorch import".
        const int rc2 = run_python_script(
            py_exe, script,
            {{"PYTHONPATH", py_path},
             {"ALIVE_TEST_FAKE_SITE", fake_site.u8string()},
             {"CALIPER_DATA_DIR", data_dir.u8string()},
             {"CALIPER_LOAD_LOG", log2.u8string()}});
        REQUIRE(rc2 == 0);

        const std::string text2 = read_text(log2);
        std::istringstream ss2(text2);
        LaunchLog host_log2;
        bool saw_plain_torch_import = false;
        while (std::getline(ss2, line)) {
            REQUIRE(host_log2.ingest_tsv_line(line));
            if (host_log2.stage(LaunchStageKey::pytorch_import).state == LaunchStageState::active) {
                CHECK_FALSE(host_log2.first_launch_scan_active());
                CHECK(host_log2.stage(LaunchStageKey::pytorch_import).label == "PyTorch import");
                saw_plain_torch_import = true;
            }
        }
        CHECK(saw_plain_torch_import);
        CHECK(host_log2.complete());
        CHECK_FALSE(host_log2.first_launch_torch());
    }
#endif
}

TEST_CASE("alive launch log: unsigned thread ID, first checkpoint, chunked polling, and bounds") {
    LaunchLog log;
    log.note_launch_started(10'000'000'000LL, "MPS");
    REQUIRE(log.ingest_tsv_line(
        "launch.torch_import.begin\tfirst_launch=1\t10200000000\t10200000000\t-1\t4201\t18446744073709551615"));
    CHECK(log.first_launch_scan_active());
    CHECK(log.stage(LaunchStageKey::python).state == LaunchStageState::done);
    CHECK(log.stage(LaunchStageKey::pytorch_import).state == LaunchStageState::active);

    // The first checkpoint closes the active stages even when the import end row is absent.
    REQUIRE(log.ingest_tsv_line(
        "launch.first_step\tstep=1\t15200000000\t15400000000\t1\t4201\t18446744073709551615"));
    CHECK(log.complete());
    CHECK_FALSE(log.first_launch_scan_active());
    CHECK(log.stage(LaunchStageKey::pytorch_import).state == LaunchStageState::done);
    CHECK(log.stage(LaunchStageKey::pytorch_import).label == "PyTorch import");
    CHECK(log.stage(LaunchStageKey::pytorch_import).detail == "verified (first launch)");
    CHECK(log.stage(LaunchStageKey::first_step).detail == "step 1");

    // A resumed checkpoint can have nonzero startup publications before it advances.
    LaunchLog direct_log;
    direct_log.note_launch_started(1'000'000'000LL, "CUDA");
    REQUIRE(direct_log.ingest_tsv_line("launch.device_warmup.begin\tcuda\t1200000000\t1200000000\t-1\t9\t9223372036854775808"));
    REQUIRE(direct_log.ingest_tsv_line("run.first_publish\tstep=8\t2200000000\t2300000000\t8\t9\t9223372036854775808"));
    REQUIRE(direct_log.ingest_tsv_line("run.step\tstep=8\t2300000000\t2400000000\t8\t9\t9223372036854775808"));
    CHECK_FALSE(direct_log.first_step_arrived());
    REQUIRE(direct_log.ingest_tsv_line("launch.first_step\tstep=9\t2400000000\t2500000000\t9\t9\t9223372036854775808"));
    CHECK(direct_log.stage(LaunchStageKey::python).state == LaunchStageState::done);
    CHECK(direct_log.stage(LaunchStageKey::device_warmup).state == LaunchStageState::done);
    CHECK(direct_log.stage(LaunchStageKey::first_step).state == LaunchStageState::done);

    // Chunked polling (> 64 KiB) across chunk boundaries + path switch resets offset.
    const fs::path tmp = fresh_test_dir("launch-log-chunked");
    const fs::path big_file = tmp / "big.tsv";
    const fs::path other_file = tmp / "other.tsv";
    std::string payload;
    payload.reserve(90 * 1024);
    for (int i = 0; i < 1500; ++i) {
        const std::int64_t t = 10'000'000'000LL + static_cast<std::int64_t>(i) * 1'000'000LL;
        payload += "run.cadence\tframe_" + std::to_string(i) + "\t" + std::to_string(t) + "\t" +
                   std::to_string(t + 500'000LL) + "\t" + std::to_string(i) +
                   "\t100\t18446744073709551615\n";
    }
    payload += "launch.first_step\tstep=1\t20000000000\t20100000000\t1\t100\t18446744073709551615\n";
    REQUIRE(payload.size() > 70 * 1024);
    write_bytes(big_file, payload);

    LaunchLog chunk_log;
    CHECK(chunk_log.poll_load_log_file(big_file.u8string()) == 1501);
    CHECK(chunk_log.complete());
    CHECK(chunk_log.file_offset() == payload.size());

    write_bytes(other_file, "launch.python\tready\t1000\t2000\t-1\t1\t18446744073709551615\n");
    CHECK(chunk_log.poll_load_log_file(other_file.u8string()) == 1);
    CHECK(chunk_log.file_offset() < payload.size());

    // One-decimal seconds formatting (0.1 s units everywhere) and bounds safety.
    CHECK(format_elapsed_seconds(-5.0) == "0.0 s");
    CHECK(format_elapsed_seconds(std::numeric_limits<double>::quiet_NaN()) == "0.0 s");
    CHECK(format_elapsed_seconds(std::numeric_limits<double>::infinity()) == "0.0 s");
    CHECK(format_elapsed_seconds(0.0) == "0.0 s");
    CHECK(format_elapsed_seconds(0.18) == "0.2 s");
    CHECK(format_elapsed_seconds(4.80) == "4.8 s");
    CHECK(format_elapsed_seconds(12.34) == "12.3 s");
    CHECK(format_elapsed_seconds(64.2) == "64.2 s");
    CHECK_FALSE(format_elapsed_seconds(1.0e300).empty());

    LaunchStageEntry entry;
    entry.state = LaunchStageState::done;
    entry.start_ns = std::numeric_limits<std::int64_t>::min();
    entry.end_ns = 1000;
    CHECK(entry.elapsed_seconds(0) > 0.0);
    entry.start_ns = 5000;
    entry.end_ns = 1000;
    CHECK(entry.elapsed_seconds(0) == doctest::Approx(0.0));
}

// ---- 8. View Loading Reason Lines -------------------------------------------

TEST_CASE("alive reason lines: real integer counts, indeterminate fallback, and all-at-once reveal") {
    ReasonLineInput in;
    in.total_pieces = 8;
    in.compiled_pieces = 3;
    ViewGateStatus g = evaluate_view_reason(in);
    CHECK(g.covered);
    CHECK(g.reason_line == "compiling 5 pieces");
    REQUIRE(g.progress_01.has_value());
    CHECK_FALSE(g.indeterminate());
    CHECK(*g.progress_01 == doctest::Approx(3.0f / 8.0f));

    // GPU programs without a total count -> indeterminate.
    in.compiled_pieces = 8;
    in.installing_gpu_programs = 2;
    g = evaluate_view_reason(in);
    CHECK(g.covered);
    CHECK(g.reason_line == "installing GPU programs");
    CHECK(g.indeterminate());

    // GPU programs with real counts -> exact fraction.
    in.gpu_programs_installed = 2;
    in.gpu_programs_total = 4;
    g = evaluate_view_reason(in);
    CHECK(g.covered);
    CHECK(g.reason_line == "installing GPU programs");
    REQUIRE(g.progress_01.has_value());
    CHECK(*g.progress_01 == doctest::Approx(0.5f));

    // Waiting for step without current_step -> indeterminate.
    in.installing_gpu_programs = 0;
    in.gpu_programs_installed = 4;
    in.pending_sources = {"live:probe_images"};
    in.target_step = 20;
    g = evaluate_view_reason(in);
    CHECK(g.covered);
    CHECK(g.reason_line == "waiting for probe images, step 20");
    CHECK(g.indeterminate());

    // Waiting for step with real wait_start_step and current_step -> exact fraction.
    in.wait_start_step = 0;
    in.current_step = 16;
    g = evaluate_view_reason(in);
    CHECK(g.covered);
    CHECK(g.reason_line == "waiting for probe images, step 20");
    REQUIRE(g.progress_01.has_value());
    CHECK(*g.progress_01 == doctest::Approx(0.8f));

    // Stages without counts are always indeterminate.
    ReasonLineInput py_in;
    py_in.starting_python = true;
    CHECK(evaluate_view_reason(py_in).indeterminate());

    ReasonLineInput up_in;
    up_in.uploading_gpu = true;
    CHECK(evaluate_view_reason(up_in).indeterminate());

    ReasonLineInput rf_in;
    rf_in.rendering_first_frame = true;
    CHECK(evaluate_view_reason(rf_in).indeterminate());

    in.pending_sources.clear();
    in.target_step.reset();
    in.current_step.reset();
    g = evaluate_view_reason(in);
    CHECK_FALSE(g.covered);
    CHECK(g.reason_line.empty());
    CHECK(g.indeterminate());

    // Negative total_pieces must not overflow signed arithmetic.
    ReasonLineInput neg_in;
    neg_in.total_pieces = std::numeric_limits<int>::min();
    neg_in.compiled_pieces = 5;
    neg_in.installing_gpu_programs = 1;
    g = evaluate_view_reason(neg_in);
    CHECK(g.covered);
    CHECK(g.reason_line == "installing GPU programs");
    CHECK(g.indeterminate());
}

// ---- 9. Headless Dear ImGui Render + Click Interaction + Zero ImGui Errors --

TEST_CASE("alive ui: renders all eight widgets headlessly with floating Details, clickable status bar, and zero errors") {
    HeadlessImGuiHarness ui;

    HeartbeatSnapshot hb;
    hb.run_state = "running";
    hb.has_step = true;
    hb.step = 148;
    hb.has_rate = true;
    hb.steps_per_sec = 42.3;
    hb.pulse = 0.75f;
    hb.summary_text = "running \xC2\xB7 step 148 \xC2\xB7 42.3 steps/s";

    FreshnessTracker fresh_tracker;
    const std::int64_t wall_now = 1'765'000'100LL * kNsPerSec;
    fresh_tracker.observe_stamp("caught_up", ViewStamp{148, wall_now}, wall_now);
    fresh_tracker.observe_stamp("behind_view", ViewStamp{90, wall_now - 24 * kNsPerSec}, wall_now);
    const FreshnessRunContext run_148{true, false, 148};
    const ViewFreshness fresh_ok = fresh_tracker.evaluate("caught_up", wall_now, run_148);
    const ViewFreshness fresh_behind = fresh_tracker.evaluate("behind_view", wall_now, run_148);

    TabMark tab_unread;
    tab_unread.tab_id = "digit_occ";
    tab_unread.is_active = false;
    tab_unread.has_unread_data = true;

    TabMark tab_loss;
    tab_loss.tab_id = "stroke_ev";
    tab_loss.is_active = false;
    tab_loss.has_snapshot_loss = true;
    tab_loss.lost_events = 3;
    tab_loss.loss_tooltip = "3 snapshots lost on Stroke Grid (step 142)";

    const std::vector<LossSample> samples = {{1, 1.4f}, {2, 0.9f}, {3, 0.4f}, {4, 0.184f}};
    const SparklineModel spark = build_run_sparkline("train/loss", samples, 64);

    AgentPresenceSnapshot presence;
    presence.kind = AgentActivityKind::waiting_approval;
    presence.agent_title = "Caliper Builder";
    presence.active_target = "run.start";
    presence.text = describe_agent_action_plain("run.start", "", true);
    presence.active = true;
    presence.attention_needed = true;

    ConnectionInput conn_in;
    conn_in.device_name = "NVIDIA GB10";
    conn_in.backend_name = "CUDA";
    conn_in.attached = true;
    conn_in.is_network_stream = true;
    conn_in.producer_alive = true;
    const ConnectionPillModel pill = evaluate_connection_pill(conn_in);

    LaunchLog log;
    log.note_launch_started(10'000'000'000LL, "MPS");
    log.ingest_tsv_line("launch.python\tready\t10000000000\t10150000000\t-1\t1\t1");
    log.ingest_tsv_line("launch.torch_import.begin\tfirst_launch=1\t10150000000\t10150000000\t-1\t1\t1");
    const std::int64_t now_ns = 14'950'000'000LL;

    ReasonLineInput r_in;
    r_in.total_pieces = 8;
    r_in.compiled_pieces = 3;
    const ViewGateStatus covered_gate = evaluate_view_reason(r_in);

    ReasonLineInput r_indet;
    r_indet.starting_python = true;
    const ViewGateStatus indet_gate = evaluate_view_reason(r_indet);

    ReasonLineInput r_ready;
    r_ready.total_pieces = 3;
    r_ready.compiled_pieces = 3;
    const ViewGateStatus ready_gate = evaluate_view_reason(r_ready);

    ImRect r_hb, r_fresh_hdr, r_fresh_inline, r_tab1, r_tab2, r_spark, r_pres, r_pill;
    ImRect r_log_bar, r_details_btn, r_close_btn, r_cover, r_indet_cover, r_ready_cover;
    bool tab_clicked = false;
    bool hb_clicked = false;

    auto draw_all = [&]() {
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(1280.0f, 800.0f));
        ImGui::Begin("##alive_headless_test", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);

        r_hb = draw_status_heartbeat(hb, &hb_clicked, log.has_launch());
        r_fresh_inline = draw_view_freshness_inline(fresh_ok);
        r_fresh_hdr = draw_view_freshness_in_header(ImGui::GetWindowDrawList(),
                                                    ImRect(ImVec2(400.0f, 10.0f), ImVec2(900.0f, 34.0f)),
                                                    fresh_behind);
        r_tab1 = draw_instrument_tab_item("tab_occ", "Digit Occlusion", tab_unread, &tab_clicked);
        ImGui::SameLine(0.0f, 0.0f);
        r_tab2 = draw_instrument_tab_item("tab_str", "Stroke Evidence", tab_loss);
        draw_tab_activity_marks_after_label(r_tab2, r_tab2.Min.x + 80.0f, tab_loss, 1.0f);
        r_spark = draw_run_sparkline(spark);
        r_pres = draw_agent_presence(presence);
        r_pill = draw_connection_pill(pill);
        r_log_bar = draw_launch_log(log, now_ns, 640.0f, &r_details_btn, &r_close_btn);

        r_cover = draw_view_loading_cover(ImRect(ImVec2(20.0f, 420.0f), ImVec2(420.0f, 700.0f)),
                                          covered_gate, "Class Separation");
        r_indet_cover = draw_view_loading_cover(ImRect(ImVec2(440.0f, 420.0f), ImVec2(840.0f, 700.0f)),
                                                indet_gate, "Digit Occlusion", 0.4);
        r_ready_cover = draw_view_loading_cover(ImRect(ImVec2(860.0f, 420.0f), ImVec2(1260.0f, 700.0f)),
                                                ready_gate, "Training Loss");

        ImGui::End();
    };

    // Frame 1: settle layout and verify every widget reports positive bounds.
    ui.frame(draw_all);
    CHECK(r_hb.GetWidth() > 0.0f);
    CHECK(r_hb.GetHeight() > 0.0f);
    CHECK(r_fresh_inline.GetWidth() > 0.0f);
    CHECK(r_fresh_hdr.GetWidth() > 0.0f);
    CHECK(r_tab1.GetWidth() > 0.0f);
    CHECK(r_tab2.GetWidth() > 0.0f);
    CHECK(r_spark.GetWidth() > 96.0f);
    CHECK(r_pres.GetWidth() > 0.0f);
    CHECK(r_pill.GetWidth() > 0.0f);
    CHECK(r_log_bar.GetWidth() == doctest::Approx(640.0f));
    CHECK(r_details_btn.GetWidth() > 0.0f);
    CHECK(r_details_btn.GetHeight() > 0.0f);
    // Name-only "Details" button must stay compact (no shortcut key prefix such as "⌘L Details" or "F3 Details").
    CHECK(r_details_btn.GetWidth() < 90.0f);
    CHECK(r_cover.GetWidth() == doctest::Approx(400.0f));
    CHECK(r_indet_cover.GetWidth() == doctest::Approx(400.0f));
    CHECK(r_ready_cover.GetWidth() == doctest::Approx(0.0f));
    CHECK_FALSE(log.details_open());
    CHECK_FALSE(tab_clicked);
    CHECK_FALSE(hb_clicked);

    // Clicking the name-only "Details" button opens the floating drop-down WITHOUT changing r_log_bar height!
    const float closed_height = r_log_bar.GetHeight();
    const ImVec2 click_pt = r_details_btn.GetCenter();
    ui.frame(draw_all, [&](ImGuiIO& io) {
        io.AddMousePosEvent(click_pt.x, click_pt.y);
    });
    ui.frame(draw_all, [&](ImGuiIO& io) {
        io.AddMousePosEvent(click_pt.x, click_pt.y);
        io.AddMouseButtonEvent(0, true);
    });
    ui.frame(draw_all, [&](ImGuiIO& io) {
        io.AddMousePosEvent(click_pt.x, click_pt.y);
        io.AddMouseButtonEvent(0, false);
    });
    CHECK(log.details_open());

    ui.frame(draw_all);
    // Views below never move or resize when Details opens because the bar reserves only 1 line.
    CHECK(r_log_bar.GetHeight() == doctest::Approx(closed_height));
    CHECK(r_close_btn.GetWidth() > 0.0f);
    CHECK(r_close_btn.GetWidth() < 80.0f);

    // Clicking the name-only "Close" button in the floating drop-down closes Details.
    const ImVec2 close_pt = r_close_btn.GetCenter();
    ui.frame(draw_all, [&](ImGuiIO& io) {
        io.AddMousePosEvent(close_pt.x, close_pt.y);
    });
    ui.frame(draw_all, [&](ImGuiIO& io) {
        io.AddMousePosEvent(close_pt.x, close_pt.y);
        io.AddMouseButtonEvent(0, true);
    });
    ui.frame(draw_all, [&](ImGuiIO& io) {
        io.AddMousePosEvent(close_pt.x, close_pt.y);
        io.AddMouseButtonEvent(0, false);
    });
    CHECK_FALSE(log.details_open());

    // Clicking the status-bar run state fires out_clicked so the finished launch log stays reachable.
    const ImVec2 hb_pt = r_hb.GetCenter();
    ui.frame(draw_all, [&](ImGuiIO& io) {
        io.AddMousePosEvent(hb_pt.x, hb_pt.y);
    });
    ui.frame(draw_all, [&](ImGuiIO& io) {
        io.AddMousePosEvent(hb_pt.x, hb_pt.y);
        io.AddMouseButtonEvent(0, true);
    });
    ui.frame(draw_all, [&](ImGuiIO& io) {
        io.AddMousePosEvent(hb_pt.x, hb_pt.y);
        io.AddMouseButtonEvent(0, false);
    });
    CHECK(hb_clicked);

    // Clicking an instrument tab fires its clicked output.
    const ImVec2 tab_pt = r_tab1.GetCenter();
    ui.frame(draw_all, [&](ImGuiIO& io) {
        io.AddMousePosEvent(tab_pt.x, tab_pt.y);
    });
    ui.frame(draw_all, [&](ImGuiIO& io) {
        io.AddMousePosEvent(tab_pt.x, tab_pt.y);
        io.AddMouseButtonEvent(0, true);
    });
    ui.frame(draw_all, [&](ImGuiIO& io) {
        io.AddMousePosEvent(tab_pt.x, tab_pt.y);
        io.AddMouseButtonEvent(0, false);
    });
    CHECK(tab_clicked);

    // Test draw_launch_log_overlay after first step dismissed the content bar and status bar reopens Details.
    log.note_first_step_arrived(16'000'000'000LL);
    CHECK(log.content_bar_dismissed());
    CHECK_FALSE(log.should_show_content_bar());
    log.toggle_details();
    CHECK(log.should_show_details_dropdown());
    ImRect overlay_bb, ov_details_btn, ov_close_btn;
    auto draw_overlay_only = [&]() {
        overlay_bb = draw_launch_log_overlay(ImRect(ImVec2(0.0f, 48.0f), ImVec2(1280.0f, 770.0f)),
                                             log, 16'000'000'000LL, 1.0f, &ov_details_btn, &ov_close_btn);
    };
    ui.frame(draw_overlay_only);
    CHECK(overlay_bb.GetWidth() > 0.0f);
    CHECK(overlay_bb.GetHeight() > 0.0f);
    CHECK(ov_details_btn.GetWidth() == doctest::Approx(0.0f));
    CHECK(ov_close_btn.GetWidth() > 0.0f);

    const ImVec2 ov_close_pt = ov_close_btn.GetCenter();
    ui.frame(draw_overlay_only, [&](ImGuiIO& io) {
        io.AddMousePosEvent(ov_close_pt.x, ov_close_pt.y);
    });
    ui.frame(draw_overlay_only, [&](ImGuiIO& io) {
        io.AddMousePosEvent(ov_close_pt.x, ov_close_pt.y);
        io.AddMouseButtonEvent(0, true);
    });
    ui.frame(draw_overlay_only, [&](ImGuiIO& io) {
        io.AddMousePosEvent(ov_close_pt.x, ov_close_pt.y);
        io.AddMouseButtonEvent(0, false);
    });
    CHECK_FALSE(log.details_open());
    CHECK_FALSE(log.should_show_details_dropdown());

    // AgentActivityKind::none renders nothing (empty ImRect).
    ImRect r_none_pres;
    ui.frame([&]() {
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(400.0f, 200.0f));
        ImGui::Begin("##alive_none_test", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        r_none_pres = draw_agent_presence(AgentPresenceSnapshot{});
        ImGui::End();
    });
    CHECK(r_none_pres.GetWidth() == doctest::Approx(0.0f));

    // Zero ImGui errors across all rendered frames.
    CHECK(ui.errors.empty());
}

TEST_CASE("view_header_format: freshness hook defaults to nullopt and routes cleanly") {
    set_panel_header_freshness_fn(nullptr);
    CHECK_FALSE(query_panel_header_freshness("class_projection").has_value());

    set_panel_header_freshness_fn([](std::string_view panel_id) -> std::optional<PanelHeaderFreshness> {
        if (panel_id != "class_projection") return std::nullopt;
        return PanelHeaderFreshness{"step 90", "updated 12 s ago", true};
    });
    const auto hit = query_panel_header_freshness("class_projection");
    REQUIRE(hit.has_value());
    CHECK(hit->step_text == "step 90");
    CHECK(hit->age_text == "updated 12 s ago");
    CHECK(hit->is_behind);
    CHECK_FALSE(query_panel_header_freshness("other_panel").has_value());
    set_panel_header_freshness_fn(nullptr);
}

TEST_CASE("ViewLoading: live UI piece counts report real fractions and singular/plural text") {
    caliper_host::ViewLoading loading(/*collect=*/true, /*project=*/true);
    caliper_host::ViewLoading::note_live_ui_pieces(1, 4);
    CHECK(loading.has_status());
    const auto st3 = loading.stage();
    REQUIRE(st3.has_value());
    CHECK(st3->id == caliper::LoadStageId::ui_compile);
    CHECK(st3->description() == "compiling 3 pieces");
    REQUIRE(st3->fraction().has_value());
    CHECK(*st3->fraction() == doctest::Approx(0.25));

    caliper_host::ViewLoading::note_live_ui_pieces(3, 4);
    const auto st1 = loading.stage();
    REQUIRE(st1.has_value());
    CHECK(st1->description() == "compiling 1 piece");
    REQUIRE(st1->fraction().has_value());
    CHECK(*st1->fraction() == doctest::Approx(0.75));

    caliper_host::ViewLoading::note_live_ui_pieces(4, 4);
    CHECK_FALSE(loading.has_status());
    CHECK_FALSE(loading.stage().has_value());
}

TEST_CASE("AliveHost: launch lifecycle, reconnect endpoint, tab marks, and reset") {
    AliveHost& host = alive_host();
    host.reset();

    const fs::path tmp = fresh_test_dir("alive_host_wiring");
    const fs::path bp_a = tmp / "tab_a.blueprint.toml";
    const fs::path bp_b = tmp / "tab_b.blueprint.toml";
    {
        std::ofstream f(bp_a);
        f << "caliper_blueprint = 4\n"
             "[instrument]\n"
             "title = \"Tab A\"\n"
             "[[source]]\n"
             "id = \"loss\"\n"
             "catalog = \"live:loss\"\n"
             "history = 64\n"
             "[[panel]]\n"
             "id = \"loss_panel\"\n"
             "primitive = \"series\"\n"
             "bind = { y = \"loss\" }\n";
    }
    {
        std::ofstream f(bp_b);
        f << "caliper_blueprint = 4\n"
             "[instrument]\n"
             "title = \"Tab B\"\n"
             "[[source]]\n"
             "id = \"probe\"\n"
             "catalog = \"live:probe.logits\"\n"
             "history = 64\n"
             "[[panel]]\n"
             "id = \"probe_panel\"\n"
             "primitive = \"series\"\n"
             "bind = { y = \"probe\" }\n";
    }

    caliper_host::DeviceInfo mac_dev;
    mac_dev.kind = CALIPER_DEV_METAL;
    mac_dev.name = "Apple M4 Max";

    // 1. Launch starting: status bar must show starting, connection pill must not say offline.
    AliveHostFrameInput in;
    in.steady_now_ns = 10 * kNsPerSec;
    in.wall_now_ns = 1'765'000'000LL * kNsPerSec;
    in.renderer_name = "metal";
    in.device = &mac_dev;
    in.app_launch_inflight = true;
    in.managed_run_id = "run-1";
    in.app_launch_owns_managed_run = true;
    in.managed_run_state = "starting";
    in.live_url = "ws://127.0.0.1:43210/v3/stream?token=secret_token_value_123456";
    in.attached = true;
    in.live_pending = true;
    in.producer_alive = false;
    in.tabs = {{"tab_a", bp_a.string()}, {"tab_b", bp_b.string()}};
    in.active_tab_id = "tab_a";
    {
        caliper_builder::ProgramStatus p1;
        p1.id = "p1";
        p1.state = "compiled";
        caliper_builder::ProgramStatus p2;
        p2.id = "p2";
        p2.state = "waiting";
        in.program_statuses = {p1, p2};
    }
    host.sync(in);

    CHECK(host.heartbeat().run_state == "starting");
    CHECK(host.heartbeat().summary_text.find("idle") == std::string::npos);
    CHECK(host.connection().state == ConnectionRouteState::starting);
    CHECK(host.connection().text == "Mac \xC2\xB7 Metal \xC2\xB7 starting");
    CHECK(host.launch_log().should_show_content_bar());
    CHECK(host.launch_log().stage(LaunchStageKey::gpu_programs).detail == "1 / 2");

    // 2. First step arrives: launch content bar leaves immediately; hidden tab gets unread mark + #351 loss.
    in.steady_now_ns = 13 * kNsPerSec;
    in.wall_now_ns += 3 * kNsPerSec;
    in.app_launch_inflight = false;
    in.app_launch_owns_managed_run = false;
    in.managed_run_state = "running";
    in.live_pending = false;
    in.producer_alive = true;
    in.live_run_state = "running";
    in.attached_managed_run_id = "run-1";
    in.live_step = 0;
    host.sync(in);
    CHECK_FALSE(host.launch_log().first_step_arrived());
    in.live_step = 1;
    in.live_views = {
        ObservedLiveView{"loss", 1, 1, 0, std::nullopt},
        ObservedLiveView{"probe.logits", 1, 1, 0, std::nullopt},
    };
    host.sync(in);

    CHECK(host.launch_log().first_step_arrived());
    CHECK_FALSE(host.launch_log().should_show_content_bar());
    CHECK(host.heartbeat().run_state == "running");
    CHECK(host.connection().state == ConnectionRouteState::local);
    CHECK(host.connection().text == "Mac \xC2\xB7 Metal \xC2\xB7 local");
    CHECK_FALSE(host_tab_activity("tab_b", false).has_unread_data);

    // Advance hidden tab's source and report a #351 drop.
    in.steady_now_ns = 14 * kNsPerSec;
    in.wall_now_ns += 1 * kNsPerSec;
    in.live_step = 4;
    in.live_views = {
        ObservedLiveView{"loss", 4, 4, 0, std::nullopt},
        ObservedLiveView{"probe.logits", 2, 4, 2, caliper_live::SnapshotLoss{1u, 99u}},
    };
    host.sync(in);

    const TabMark hidden_mark = host_tab_activity("tab_b", false);
    CHECK(hidden_mark.has_unread_data);
    CHECK(hidden_mark.has_snapshot_loss);
    CHECK(hidden_mark.loss_tooltip.find("2 snapshots lost") != std::string::npos);
    CHECK(hidden_mark.loss_tooltip.find("step ") == std::string::npos);
    CHECK(hidden_mark.loss_tooltip.find("99") == std::string::npos);

    // Selecting tab_b clears unread immediately while preserving snapshot loss on the selected tab.
    in.active_tab_id = "tab_b";
    host.sync(in);
    const TabMark selected_loss_mark = host_tab_activity("tab_b", true);
    CHECK_FALSE(selected_loss_mark.has_unread_data);
    CHECK(selected_loss_mark.has_snapshot_loss);
    CHECK(selected_loss_mark.loss_tooltip.find("2 snapshots lost") != std::string::npos);

    // Run Again after mnist-1 finished ignores stale ended-run launch.tsv and dead stream step while launch is in flight.
    in.steady_now_ns = 15 * kNsPerSec;
    in.wall_now_ns += 1 * kNsPerSec;
    in.attached = true;
    in.producer_alive = false;
    in.live_step = 4;
    in.live_run_state = "finished";
    in.managed_run_id = "mnist-1";
    in.managed_run_state = "finished";
    host.sync(in);
    CHECK(host.heartbeat().run_state == "finished");
    CHECK(host.heartbeat().step == 4);

    in.steady_now_ns = 16 * kNsPerSec;
    in.wall_now_ns += 1 * kNsPerSec;
    in.app_launch_inflight = true;
    // Frame N: even if demo_runs_cache_ still carries finished mnist-1 and its old launch.tsv,
    // AliveHost must keep the new launch active and unpoisoned until mnist-2 arrives.
    host.sync(in);
    const std::int64_t rerun_launch_start_ns = host.launch_log().launch_start_ns();
    CHECK(host.launch_log().has_launch());
    CHECK_FALSE(host.launch_log().first_step_arrived());
    CHECK(host.launch_log().should_show_content_bar());
    CHECK(host.heartbeat().run_state == "starting");
    CHECK(host.connection().state == ConnectionRouteState::starting);
    CHECK(host.connection().text == "Mac \xC2\xB7 Metal \xC2\xB7 starting");

    // Frame N+1: app_launch_inflight clears after start_demo_run while managed_run_id is still
    // stale ended mnist-1 and live_url still holds the loopback URL. Launch state must persist.
    in.steady_now_ns = 17 * kNsPerSec;
    in.wall_now_ns += 1 * kNsPerSec;
    in.app_launch_inflight = false;
    host.sync(in);
    CHECK(host.launch_log().has_launch());
    CHECK_FALSE(host.launch_log().first_step_arrived());
    CHECK(host.launch_log().should_show_content_bar());
    CHECK(host.launch_log().launch_start_ns() == rerun_launch_start_ns);
    CHECK(host.heartbeat().run_state == "starting");
    CHECK(host.connection().state == ConnectionRouteState::starting);
    CHECK(host.connection().text == "Mac \xC2\xB7 Metal \xC2\xB7 starting");

    // Frame N+2: mnist-2 enters starting and is adopted into the active launch log without reset.
    const fs::path mnist2_launch_tsv = tmp / "mnist2_launch.tsv";
    write_bytes(mnist2_launch_tsv, "launch.python\tready\t17500000000\t17800000000\t-1\t100\t1\n");
    in.steady_now_ns = 18 * kNsPerSec;
    in.wall_now_ns += 1 * kNsPerSec;
    in.managed_run_id = "mnist-2";
    in.app_launch_owns_managed_run = true;
    in.managed_run_state = "starting";
    in.load_log_path = mnist2_launch_tsv.string();
    host.sync(in);
    CHECK(host.launch_log().has_launch());
    CHECK_FALSE(host.launch_log().first_step_arrived());
    CHECK(host.launch_log().should_show_content_bar());
    CHECK(host.launch_log().launch_start_ns() == rerun_launch_start_ns);
    CHECK(host.launch_log().stage(LaunchStageKey::python).state == LaunchStageState::done);
    CHECK(host.heartbeat().run_state == "starting");
    CHECK(host.connection().state == ConnectionRouteState::starting);
    CHECK(host.connection().text == "Mac \xC2\xB7 Metal \xC2\xB7 starting");

    // Frame N+3: mnist-2 remains starting after adoption while the old dead mnist-1 stream is still
    // attached; stale step/finished state from mnist-1 must not flip the pill back to ended.
    in.steady_now_ns = 19 * kNsPerSec;
    in.wall_now_ns += 1 * kNsPerSec;
    host.sync(in);
    CHECK(host.launch_log().has_launch());
    CHECK_FALSE(host.launch_log().first_step_arrived());
    CHECK(host.launch_log().should_show_content_bar());
    CHECK(host.heartbeat().run_state == "starting");
    CHECK(host.connection().state == ConnectionRouteState::starting);
    CHECK(host.connection().text == "Mac \xC2\xB7 Metal \xC2\xB7 starting");

    // 3. Unmanaged remote streams (SSH loopback tunnel and direct host) clear stale local
    // launch records, omit local viewer hardware without renaming the label, put host:port
    // in the reconnect tooltip without token, and clear prior-disconnect view stamps on reconnect.
    auto check_remote_pill_clean = [](const ConnectionPillModel& pill) {
        CHECK(pill.device_short.empty());
        CHECK(pill.backend_short.empty());
        for (const std::string* field : {&pill.text, &pill.tooltip}) {
            CHECK(field->find("Mac") == std::string::npos);
            CHECK(field->find("Metal") == std::string::npos);
            CHECK(field->find("Host") == std::string::npos);
            CHECK(field->find("CPU") == std::string::npos);
            CHECK(field->find("Remote") == std::string::npos);
            CHECK(field->find("Stream") == std::string::npos);
            CHECK(field->find("token") == std::string::npos);
        }
    };

    const fs::path stale_launch_tsv = tmp / "stale_local_launch.tsv";
    write_bytes(stale_launch_tsv, "launch.python\tready\t10000000000\t10150000000\t-1\t100\t1\n");

    REQUIRE(host.launch_log().has_launch());
    AliveHostFrameInput ssh_remote;
    ssh_remote.steady_now_ns = 20 * kNsPerSec;
    ssh_remote.wall_now_ns = in.wall_now_ns + 1 * kNsPerSec;
    ssh_remote.renderer_name = "metal";
    ssh_remote.device = &mac_dev;
    ssh_remote.load_log_path = stale_launch_tsv.string();
    ssh_remote.live_url = "ws://127.0.0.1:8765/v3/stream?token=secret1";
    ssh_remote.live_session = "ssh-remote-sess-1";
    ssh_remote.attached = true;
    ssh_remote.net_attachment = NetAttachment::pending;
    ssh_remote.producer_alive = false;
    ssh_remote.program_statuses = in.program_statuses;
    host.sync(ssh_remote);

    CHECK_FALSE(host.launch_log().has_launch());
    CHECK_FALSE(host.launch_log().should_show_content_bar());
    CHECK(host.heartbeat().run_state == "starting");
    CHECK(host.connection().state == ConnectionRouteState::starting);
    CHECK(host.connection().text == "starting");
    CHECK(host.connection().tooltip == "starting remote stream");
    check_remote_pill_clean(host.connection());

    ssh_remote.steady_now_ns = 21 * kNsPerSec;
    ssh_remote.wall_now_ns += 1 * kNsPerSec;
    ssh_remote.net_attachment = NetAttachment::attached;
    ssh_remote.producer_alive = true;
    ssh_remote.live_run_state = "running";
    ssh_remote.live_step = 5;
    ssh_remote.live_views = {ObservedLiveView{"loss", 5, 5, 0, std::nullopt}};
    host.sync(ssh_remote);

    CHECK_FALSE(host.launch_log().has_launch());
    CHECK(host.heartbeat().run_state == "running");
    CHECK(host.connection().state == ConnectionRouteState::live);
    CHECK(host.connection().text == "live");
    CHECK(host.connection().tooltip == "remote live stream");
    check_remote_pill_clean(host.connection());

    AliveHostFrameInput remote;
    remote.steady_now_ns = 22 * kNsPerSec;
    remote.wall_now_ns = ssh_remote.wall_now_ns + 4 * kNsPerSec;
    remote.renderer_name = "metal";
    remote.device = &mac_dev;
    remote.load_log_path = stale_launch_tsv.string();
    remote.live_url = "ws://gb10-spark:8765/v3/stream?token=super_secret_token_999999";
    remote.live_session = "remote-sess-1";
    remote.attached = true;
    remote.producer_alive = true;
    remote.live_run_state = "running";
    remote.live_step = 20;
    remote.live_views = {ObservedLiveView{"loss", 10, 20, 0, std::nullopt}};
    remote.program_statuses = in.program_statuses;
    host.sync(remote);

    CHECK_FALSE(host.launch_log().has_launch());
    CHECK(host.connection().state == ConnectionRouteState::live);
    CHECK(host.connection().text == "live");
    CHECK(host.connection().tooltip == "remote live stream");
    check_remote_pill_clean(host.connection());
    CHECK(host.freshness().evaluate("live:loss", remote.wall_now_ns).has_data);

    remote.steady_now_ns = 23 * kNsPerSec;
    remote.wall_now_ns += 1 * kNsPerSec;
    remote.producer_alive = false;
    remote.net_attachment = NetAttachment::reconnecting;
    remote.net_problem = "reconnecting to server";
    host.sync(remote);

    CHECK_FALSE(host.launch_log().has_launch());
    CHECK(host.connection().state == ConnectionRouteState::reconnecting);
    CHECK(host.connection().text == "reconnecting\xE2\x80\xA6");
    CHECK(host.connection().tooltip == "Reconnecting to gb10-spark:8765");
    check_remote_pill_clean(host.connection());

    remote.steady_now_ns = 24 * kNsPerSec;
    remote.wall_now_ns += 1 * kNsPerSec;
    remote.producer_alive = true;
    remote.net_attachment = NetAttachment::attached;
    remote.net_problem.clear();
    remote.live_step = std::nullopt;
    remote.live_views.clear();
    host.sync(remote);

    CHECK_FALSE(host.launch_log().has_launch());
    CHECK(host.connection().state == ConnectionRouteState::live);
    CHECK(host.connection().text == "live");
    CHECK(host.connection().tooltip == "remote live stream");
    check_remote_pill_clean(host.connection());
    CHECK_FALSE(host.freshness().evaluate("live:loss", remote.wall_now_ns).has_data);

    // Loopback host-boundary and direct-caller isolation: hosts starting with "localhost" or
    // "127.0.0.1" (such as localhost.example.com or 127.0.0.10) are remote streams even when a
    // direct caller still passes stale managed_run_id/managed_run_state/app_launch_inflight.
    AliveHostFrameInput lookalike_remote;
    lookalike_remote.steady_now_ns = 25 * kNsPerSec;
    lookalike_remote.wall_now_ns = remote.wall_now_ns + 1 * kNsPerSec;
    lookalike_remote.renderer_name = "metal";
    lookalike_remote.device = &mac_dev;
    lookalike_remote.live_url = "ws://localhost.example.com:8765/v3/stream";
    lookalike_remote.live_session = "lookalike-remote-sess-1";
    lookalike_remote.attached = true;
    lookalike_remote.producer_alive = true;
    lookalike_remote.managed_run_id = "stale-local";
    lookalike_remote.managed_run_state = "finished";
    lookalike_remote.app_launch_inflight = true;
    lookalike_remote.load_log_path = stale_launch_tsv.string();
    host.sync(lookalike_remote);

    CHECK_FALSE(host.launch_log().has_launch());
    CHECK(host.heartbeat().run_state == "idle");
    CHECK(host.connection().state == ConnectionRouteState::live);
    CHECK(host.connection().text == "live");
    CHECK(host.connection().tooltip == "remote live stream");
    check_remote_pill_clean(host.connection());

    AliveHostFrameInput lookalike_ip_ended;
    lookalike_ip_ended.steady_now_ns = 26 * kNsPerSec;
    lookalike_ip_ended.wall_now_ns = lookalike_remote.wall_now_ns + 1 * kNsPerSec;
    lookalike_ip_ended.renderer_name = "metal";
    lookalike_ip_ended.device = &mac_dev;
    lookalike_ip_ended.live_url = "ws://127.0.0.10:8765/v3/stream";
    lookalike_ip_ended.live_session = "lookalike-ip-sess-1";
    lookalike_ip_ended.attached = true;
    lookalike_ip_ended.producer_alive = false;
    lookalike_ip_ended.managed_run_id = "stale-local";
    lookalike_ip_ended.managed_run_state = "starting";
    lookalike_ip_ended.app_launch_inflight = true;
    host.sync(lookalike_ip_ended);

    CHECK_FALSE(host.launch_log().has_launch());
    CHECK(host.heartbeat().run_state == "disconnected");
    CHECK(host.connection().state == ConnectionRouteState::ended);
    CHECK(host.connection().text == "ended");
    check_remote_pill_clean(host.connection());

    // 4. Static non-run workspace open never enters phantom starting state.
    host.reset();
    AliveHostFrameInput static_open;
    static_open.steady_now_ns = 30 * kNsPerSec;
    static_open.wall_now_ns = lookalike_ip_ended.wall_now_ns + 8 * kNsPerSec;
    static_open.renderer_name = "metal";
    static_open.device = &mac_dev;
    static_open.app_launch_inflight = false;
    host.sync(static_open);
    CHECK_FALSE(host.launch_log().has_launch());
    CHECK(host.heartbeat().run_state == "idle");
    CHECK(host.connection().state == ConnectionRouteState::disconnected);

    // 4. Reset detaches panel freshness hook cleanly.
    host.reset();
    CHECK_FALSE(query_panel_header_freshness("loss_panel").has_value());
    CHECK_FALSE(host.has_synced());

    std::error_code ec;
    fs::remove_all(tmp, ec);
}

TEST_CASE("AliveHost: external local attachment leaves the next managed launch independent") {
    AliveHost host;
    AliveHostFrameInput in;
    in.attached = true;
    in.live_pending = true;
    in.live_session = "local-script";
    host.sync(in);
    CHECK(host.heartbeat().run_state == "starting");
    CHECK(host.connection().state == ConnectionRouteState::starting);
    CHECK_FALSE(host.launch_log().has_launch());

    in.live_pending = false;
    in.producer_alive = true;
    in.live_views = {ObservedLiveView{"loss", 1, 9, 0, std::nullopt}};
    host.sync(in);
    CHECK(host.connection().state == ConnectionRouteState::local);
    CHECK(host.heartbeat().step == 9);
    CHECK_FALSE(host.launch_log().should_show_content_bar());

    in.attached = false;
    in.producer_alive = false;
    in.live_session.clear();
    in.live_views.clear();
    host.sync(in);
    CHECK(host.connection().state == ConnectionRouteState::disconnected);
    CHECK_FALSE(host.launch_log().has_launch());

    in.app_launch_inflight = true;
    host.sync(in);
    REQUIRE(host.launch_log().should_show_content_bar());
    in.app_launch_inflight = false;
    in.app_launch_owns_managed_run = true;
    in.managed_run_id = "managed-child";
    in.managed_run_state = "running";
    in.attached_managed_run_id = in.managed_run_id;
    in.attached = true;
    in.producer_alive = true;
    in.live_session = "managed-session";
    in.live_step = 9;
    host.sync(in);
    CHECK_FALSE(host.launch_log().first_step_arrived());
    CHECK(host.launch_log().should_show_content_bar());

    in.live_step = 10;
    host.sync(in);
    CHECK(host.launch_log().first_step_arrived());
    CHECK_FALSE(host.launch_log().should_show_content_bar());
}

TEST_CASE("AliveHost: network pending and retry follow the producer attachment") {
    AliveHost host;
    AliveHostFrameInput in;
    in.live_url = "ws://example.test:8765/v3/stream?token=private";
    in.attached = true;
    in.producer_alive = true;
    in.live_pending = true;
    in.net_attachment = NetAttachment::pending;
    in.live_session = "external";
    in.net_problem = "the server holds no live session yet";
    host.sync(in);
    CHECK(host.heartbeat().run_state == "starting");
    CHECK(host.connection().state == ConnectionRouteState::starting);
    CHECK_FALSE(host.launch_log().has_launch());

    SUBCASE("A terminal failure ends the initial wait") {
        in.producer_alive = false;
        in.live_pending = false;
        in.net_attachment = NetAttachment::ended;
        in.net_problem = "the stream connection failed";
        host.sync(in);
        CHECK(host.heartbeat().run_state == "finished");
        CHECK(host.connection().state == ConnectionRouteState::ended);
        CHECK_FALSE(host.launch_log().has_launch());
    }
    SUBCASE("The first view attaches and a lost connection can retry") {
        in.live_pending = false;
        in.net_attachment = NetAttachment::attached;
        in.net_problem.clear();
        in.live_views = {ObservedLiveView{"loss", 7, 9, 0, std::nullopt}};
        host.sync(in);
        CHECK(host.heartbeat().run_state == "running");
        CHECK(host.connection().state == ConnectionRouteState::live);
        CHECK(host.freshness().evaluate("live:loss", host.wall_now_ns()).has_data);

        in.producer_alive = false;
        in.net_attachment = NetAttachment::reconnecting;
        in.net_problem = "disconnected; reconnecting";
        in.live_views.clear();
        host.sync(in);
        CHECK(host.heartbeat().run_state == "disconnected");
        CHECK(host.connection().state == ConnectionRouteState::reconnecting);
        CHECK(host.connection().tooltip == "Reconnecting to example.test:8765");

        // The new hub can answer with no sessions before admitting another producer.
        in.net_problem = "the server holds no live session yet";
        host.sync(in);
        CHECK(host.heartbeat().run_state == "disconnected");
        CHECK(host.connection().state == ConnectionRouteState::reconnecting);
        CHECK(host.connection().tooltip == "Reconnecting to example.test:8765");

        in.producer_alive = true;
        in.net_attachment = NetAttachment::attached;
        in.live_session = "replacement";
        in.net_problem.clear();
        host.sync(in);
        CHECK(host.heartbeat().run_state == "idle");
        CHECK(host.connection().state == ConnectionRouteState::live);
        CHECK_FALSE(host.freshness().evaluate("live:loss", host.wall_now_ns()).has_data);

        in.live_views = {ObservedLiveView{"loss", 1, 10, 0, std::nullopt}};
        host.sync(in);
        CHECK(host.heartbeat().run_state == "running");
        CHECK(host.heartbeat().step == 10);
        CHECK(host.freshness().evaluate("live:loss", host.wall_now_ns()).has_data);

        in.producer_alive = false;
        in.net_attachment = NetAttachment::ended;
        in.live_views.clear();
        SUBCASE("The source closes without a retry") {
            in.net_problem = "the server closed the connection";
        }
        SUBCASE("An explicit terminal takes priority over retry") {
            in.net_problem = "disconnected; reconnecting";
            in.live_run_state = "finished";
        }
        host.sync(in);
        CHECK(host.heartbeat().run_state == "finished");
        CHECK(host.connection().state == ConnectionRouteState::ended);
        CHECK_FALSE(host.launch_log().has_launch());
    }
    SUBCASE("A finished managed model keeps its live connection until exit") {
        caliper_host::DeviceInfo device;
        device.kind = CALIPER_DEV_METAL;
        device.name = "Apple M4 Max";
        in.device = &device;
        in.live_url = "ws://127.0.0.1:8765/v3/stream";
        in.live_session = "managed-session";
        in.managed_run_id = in.attached_managed_run_id = "child";
        in.managed_run_state = in.live_run_state = "running";
        in.live_pending = false;
        in.net_attachment = NetAttachment::attached;
        in.net_problem.clear();
        in.live_step = 9;
        host.sync(in);
        CHECK(host.heartbeat().run_state == "running");
        CHECK(host.connection().state == ConnectionRouteState::local);

        in.live_step = 10;
        host.sync(in);
        REQUIRE(host.launch_log().first_step_arrived());
        in.managed_run_state = in.live_run_state = "finished";
        host.sync(in);
        CHECK(host.heartbeat().run_state == "finished");
        CHECK(host.heartbeat().step == 10);
        CHECK(host.connection().state == ConnectionRouteState::local);

        in.producer_alive = false;
        in.net_attachment = NetAttachment::ended;
        host.sync(in);
        CHECK(host.heartbeat().run_state == "finished");
        CHECK(host.heartbeat().step == 10);
        CHECK(host.connection().state == ConnectionRouteState::ended);
    }
}

TEST_CASE("AliveHost: Detach resets tab observations while Home preserves them") {
    AliveHost host;
    const fs::path tmp = fresh_test_dir("alive_detach_tab");
    const fs::path blueprint = tmp / "loss.blueprint.toml";
    write_bytes(blueprint, R"toml(caliper_blueprint = 4
[instrument]
title = "Loss"
[[source]]
id = "loss"
catalog = "live:loss"
history = 64
[[panel]]
id = "chart"
primitive = "series"
bind = { y = "loss" }
)toml");
    AliveHostFrameInput in;
    in.workspace_dir = tmp.string();
    in.tabs = {{"loss_tab", blueprint.string()}};
    in.active_tab_id = "loss_tab";
    in.attached = in.producer_alive = true;
    in.live_session = "session-a";
    in.live_views = {ObservedLiveView{"loss", 20, 20, 1, caliper_live::SnapshotLoss{1u, 75u}}};
    host.sync(in);
    CHECK_FALSE(host.tabs().mark_for("loss_tab").has_unread_data);
    CHECK(host.tabs().mark_for("loss_tab").has_snapshot_loss);

    in.active_tab_id.clear(); // Home retains the core.
    host.sync(in);
    CHECK(host.tabs().mark_for("loss_tab").has_snapshot_loss);
    CHECK(host.freshness().evaluate("live:loss", host.wall_now_ns()).has_data);

    in.attached = in.producer_alive = false;
    in.live_session.clear();
    in.live_views.clear();
    host.sync(in);
    CHECK_FALSE(host.tabs().mark_for("loss_tab").has_snapshot_loss);
    CHECK_FALSE(host.freshness().evaluate("live:loss", host.wall_now_ns()).has_data);

    in.active_tab_id = "other_tab";
    in.tabs.clear(); // Exercise the preserved binding with no repeat of the tab metadata.
    in.attached = in.producer_alive = true;
    in.live_session = "session-b";
    in.live_views = {ObservedLiveView{"loss", 1, 1, 0, std::nullopt}};
    host.sync(in);
    CHECK_FALSE(host.tabs().mark_for("loss_tab").has_snapshot_loss);
    CHECK_FALSE(host.tabs().mark_for("loss_tab").has_unread_data);

    in.live_views[0].updates = 2;
    in.live_views[0].step = 2;
    host.sync(in);
    CHECK(host.tabs().mark_for("loss_tab").has_unread_data);
    CHECK_FALSE(host.tabs().mark_for("loss_tab").has_snapshot_loss);
    fs::remove_all(tmp);
}

TEST_CASE("AliveHost: saved tabs isolate owned evaluation revisions and losses") {
    AliveHost host;
    const fs::path tmp = fresh_test_dir("alive_owned_tabs");
    const fs::path blueprint = tmp / "scan.blueprint.toml";
    write_bytes(blueprint, R"toml(caliper_blueprint = 4
[instrument]
title = "Scan"
[[source]]
id = "scan"
catalog = "live:eval.reply.scan"
history = 64
[[panel]]
id = "scan_panel"
primitive = "series"
bind = { y = "scan" }
)toml");
    AliveHostFrameInput in;
    in.workspace_dir = (tmp / ".").u8string();
    // Share the saved text and mtime to exercise the instrument identity in the cache.
    in.tabs = {{"scan_a", blueprint.string()}, {"scan_b", blueprint.string()}};
    in.active_tab_id = "other";
    in.attached = in.producer_alive = true;
    in.live_session = "scan-session";
    const auto wire = [&](const std::string& tab) {
        const auto owner = fs::canonical(tmp).u8string() + '\0' + "saved:" + tab;
        return "eval.owned." + caliper_builder::evaluation_lane(owner, "scan", true);
    };
    const std::string a = wire("scan_a"), b = wire("scan_b");
    REQUIRE(a != b);
    in.live_views = {ObservedLiveView{a, 1, 9, 0, std::nullopt},
                     ObservedLiveView{b, 1, 9, 0, std::nullopt}};
    host.sync(in);
    CHECK_FALSE(host.tabs().mark_for("scan_a").has_unread_data);
    CHECK_FALSE(host.tabs().mark_for("scan_b").has_unread_data);

    SUBCASE("First tab receives a revision and second tab receives the loss") {
        in.live_views = {ObservedLiveView{a, 2, 10, 0, std::nullopt}};
        host.sync(in);
        CHECK(host.tabs().mark_for("scan_a").has_unread_data);
        CHECK_FALSE(host.tabs().mark_for("scan_b").has_unread_data);

        in.live_views = {ObservedLiveView{b, 1, 9, 1, caliper_live::SnapshotLoss{1u, 75u}}};
        host.sync(in);
        CHECK_FALSE(host.tabs().mark_for("scan_b").has_unread_data);
        CHECK_FALSE(host.tabs().mark_for("scan_a").has_snapshot_loss);
        CHECK(host.tabs().mark_for("scan_b").has_snapshot_loss);
    }
    SUBCASE("Second tab receives a revision and first tab receives the loss") {
        in.live_views = {ObservedLiveView{b, 2, 10, 0, std::nullopt}};
        host.sync(in);
        CHECK(host.tabs().mark_for("scan_b").has_unread_data);
        CHECK_FALSE(host.tabs().mark_for("scan_a").has_unread_data);

        in.live_views = {ObservedLiveView{a, 1, 9, 1, caliper_live::SnapshotLoss{1u, 75u}}};
        host.sync(in);
        CHECK_FALSE(host.tabs().mark_for("scan_a").has_unread_data);
        CHECK_FALSE(host.tabs().mark_for("scan_b").has_snapshot_loss);
        CHECK(host.tabs().mark_for("scan_a").has_snapshot_loss);
    }
    fs::remove_all(tmp);
}

TEST_CASE("AliveHost: static GPU programs, build-mode overlay suppression, and workspace switch") {
    AliveHost& host = alive_host();
    host.reset();

    caliper_host::DeviceInfo mac_dev;
    mac_dev.kind = CALIPER_DEV_METAL;
    mac_dev.name = "Apple M4 Max";

    caliper_builder::ProgramStatus p_wait;
    p_wait.id = "glow_wait";
    p_wait.state = "waiting";

    caliper_builder::ProgramStatus p_comp;
    p_comp.id = "glow_comp";
    p_comp.state = "compiled";

    caliper_builder::ProgramStatus p_run;
    p_run.id = "glow_run";
    p_run.state = "running";

    // 1. Offline/static workspace with WGSL programs never starts a launch log.
    AliveHostFrameInput static_in;
    static_in.steady_now_ns = 10 * kNsPerSec;
    static_in.wall_now_ns = 1'765'000'000LL * kNsPerSec;
    static_in.renderer_name = "metal";
    static_in.device = &mac_dev;
    static_in.workspace_dir = "/tmp/ws-static-initial";
    static_in.app_launch_inflight = false;
    static_in.attached = false;
    static_in.program_statuses = {p_wait, p_comp, p_run};
    host.sync(static_in);

    CHECK_FALSE(host.launch_log().has_launch());
    CHECK_FALSE(host.launch_log().should_show_content_bar());
    CHECK(host.heartbeat().run_state == "idle");
    CHECK(host.connection().state == ConnectionRouteState::disconnected);
    CHECK(host.connection().route_short == "offline");

    // 2. Active local launch: build_mode=true suppresses draw_launch_log_overlay completely;
    // build_mode=false renders the launch bar and registers alive:launch-details.
    HeadlessImGuiHarness ui;
    const ImRect work_area(ImVec2(0.0f, 48.0f), ImVec2(1280.0f, 770.0f));

    AliveHostFrameInput run_in;
    run_in.steady_now_ns = 20 * kNsPerSec;
    run_in.wall_now_ns = static_in.wall_now_ns + 10 * kNsPerSec;
    run_in.renderer_name = "metal";
    run_in.device = &mac_dev;
    run_in.workspace_dir = "/tmp/ws-launched";
    run_in.build_mode = true;
    run_in.app_launch_inflight = true;
    run_in.app_launch_owns_managed_run = true;
    run_in.managed_run_id = "run-static-gpu-1";
    run_in.managed_run_state = "starting";
    run_in.attached = true;
    run_in.live_pending = true;
    run_in.producer_alive = false;
    run_in.program_statuses = {p_comp};
    host.sync(run_in);

    REQUIRE(host.launch_log().has_launch());
    REQUIRE(host.launch_log().should_show_content_bar());
    CHECK(host.launch_log().stage(LaunchStageKey::gpu_programs).state == LaunchStageState::done);
    CHECK(host.launch_log().stage(LaunchStageKey::gpu_programs).detail == "1 program");

    std::map<std::string, ImRect> build_items;
    ui.frame([&]() {
        host.draw_launch_log_overlay(work_area, &build_items);
    });
    CHECK(build_items.empty());
    CHECK(build_items.count("alive:launch-details") == 0);
    REQUIRE(ImGui::GetDrawData() != nullptr);
    CHECK(ImGui::GetDrawData()->TotalVtxCount == 0);

    run_in.steady_now_ns = 21 * kNsPerSec;
    run_in.wall_now_ns += 1 * kNsPerSec;
    run_in.build_mode = false;
    host.sync(run_in);

    std::map<std::string, ImRect> live_items;
    ui.frame([&]() {
        host.draw_launch_log_overlay(work_area, &live_items);
    });
    REQUIRE(live_items.count("alive:launch-details") == 1);
    const ImRect& details_bb = live_items.at("alive:launch-details");
    CHECK(details_bb.GetWidth() > 0.0f);
    CHECK(details_bb.GetHeight() > 0.0f);
    REQUIRE(ImGui::GetDrawData() != nullptr);
    CHECK(ImGui::GetDrawData()->TotalVtxCount > 0);

    run_in.steady_now_ns = 22 * kNsPerSec;
    run_in.wall_now_ns += 1 * kNsPerSec;
    run_in.build_mode = true;
    host.sync(run_in);

    std::map<std::string, ImRect> build_items_again;
    ui.frame([&]() {
        host.draw_launch_log_overlay(work_area, &build_items_again);
    });
    CHECK(build_items_again.empty());
    CHECK(build_items_again.count("alive:launch-details") == 0);
    REQUIRE(ImGui::GetDrawData() != nullptr);
    CHECK(ImGui::GetDrawData()->TotalVtxCount == 0);

    // 3. After first step completes the launch log, adding a "waiting" WGSL program does not
    // mutate the finished gpu_programs stage or make complete() false.
    run_in.steady_now_ns = 23 * kNsPerSec;
    run_in.wall_now_ns += 1 * kNsPerSec;
    run_in.build_mode = false;
    run_in.app_launch_inflight = false;
    run_in.app_launch_owns_managed_run = false;
    run_in.managed_run_state = "running";
    run_in.live_pending = false;
    run_in.producer_alive = true;
    run_in.live_run_state = "running";
    run_in.attached_managed_run_id = run_in.managed_run_id;
    run_in.live_step = 0;
    host.sync(run_in);
    CHECK_FALSE(host.launch_log().first_step_arrived());
    run_in.live_step = 1;
    run_in.live_views = {ObservedLiveView{"loss", 1, 1, 0, std::nullopt}};
    host.sync(run_in);

    REQUIRE(host.launch_log().first_step_arrived());
    REQUIRE(host.launch_log().complete());
    CHECK_FALSE(host.launch_log().should_show_content_bar());
    const LaunchStageEntry finished_gpu_stage = host.launch_log().stage(LaunchStageKey::gpu_programs);
    CHECK(finished_gpu_stage.state == LaunchStageState::done);
    CHECK(finished_gpu_stage.detail == "1 program");

    run_in.steady_now_ns = 25 * kNsPerSec;
    run_in.wall_now_ns += 2 * kNsPerSec;
    run_in.live_step = 2;
    run_in.live_views = {ObservedLiveView{"loss", 2, 2, 0, std::nullopt}};
    run_in.program_statuses = {p_comp, p_wait};
    host.sync(run_in);

    CHECK(host.launch_log().first_step_arrived());
    CHECK(host.launch_log().complete());
    CHECK_FALSE(host.launch_log().should_show_content_bar());
    const LaunchStageEntry post_gpu_stage = host.launch_log().stage(LaunchStageKey::gpu_programs);
    CHECK(post_gpu_stage.state == finished_gpu_stage.state);
    CHECK(post_gpu_stage.detail == finished_gpu_stage.detail);
    CHECK(post_gpu_stage.start_ns == finished_gpu_stage.start_ns);
    CHECK(post_gpu_stage.end_ns == finished_gpu_stage.end_ns);

    // 4. Switching workspace_dir from "/tmp/ws-launched" (completed launch) to "/tmp/ws-static"
    // (unattached, no launch, non-empty program_statuses) resets launch_log().has_launch().
    AliveHostFrameInput switch_in;
    switch_in.steady_now_ns = 30 * kNsPerSec;
    switch_in.wall_now_ns = run_in.wall_now_ns + 5 * kNsPerSec;
    switch_in.renderer_name = "metal";
    switch_in.device = &mac_dev;
    switch_in.workspace_dir = "/tmp/ws-static";
    switch_in.app_launch_inflight = false;
    switch_in.attached = false;
    switch_in.program_statuses = {p_wait, p_comp};
    host.sync(switch_in);

    CHECK_FALSE(host.launch_log().has_launch());
    CHECK_FALSE(host.launch_log().should_show_content_bar());
    CHECK(host.heartbeat().run_state == "idle");
    CHECK(host.connection().state == ConnectionRouteState::disconnected);
    CHECK(host.connection().route_short == "offline");

    CHECK(ui.errors.empty());
    host.reset();
}

TEST_CASE("AliveHost: terminal outcomes belong to the current launch") {
    AliveHost host;
    AliveHostFrameInput in;
    in.steady_now_ns = 10 * kNsPerSec;
    in.app_launch_without_child = "Cannot open the demo workspace.";
    host.sync(in);
    CHECK(host.launch_log().ended());
    CHECK_FALSE(host.launch_log().should_show_content_bar());
    CHECK(host.launch_log().stage(LaunchStageKey::first_step).detail == *in.app_launch_without_child);

    in.app_launch_without_child.reset();
    in.managed_run_id = "old";
    in.managed_run_state = "exited";
    in.app_launch_inflight = true;
    in.steady_now_ns = 12 * kNsPerSec;
    host.sync(in);
    CHECK_FALSE(host.launch_log().ended());
    CHECK(host.launch_log().should_show_content_bar());

    in.app_launch_inflight = false;
    in.managed_run_id = "unrelated";
    in.managed_run_state = "running";
    in.app_launch_without_child = "No Python interpreter was found.";
    in.steady_now_ns = 13 * kNsPerSec;
    host.sync(in);
    CHECK(host.launch_log().ended());
    CHECK(host.launch_log().stage(LaunchStageKey::first_step).detail == *in.app_launch_without_child);
    CHECK(host.launch_log().total_elapsed_seconds(20 * kNsPerSec) == doctest::Approx(1.0));

    // This child exits before the app has a frame in which it reports starting.
    in.app_launch_without_child.reset();
    in.app_launch_owns_managed_run = true;
    in.managed_run_id = "new";
    in.managed_run_state = "failed";
    in.managed_run_error = "The script ended with exit code 1.";
    in.attached = true;
    in.producer_alive = true;
    in.attached_managed_run_id = "old";
    in.live_step = 92;
    in.steady_now_ns = 14 * kNsPerSec;
    host.sync(in);
    CHECK(host.launch_log().ended());
    CHECK_FALSE(host.launch_log().first_step_arrived());
    CHECK_FALSE(host.launch_log().should_show_content_bar());
    CHECK(host.launch_log().stage(LaunchStageKey::first_step).detail == in.managed_run_error);
}

TEST_CASE("AliveHost: only the created child can take the provisional launch log") {
    AliveHost host;
    AliveHostFrameInput in;
    in.workspace_dir = "/workspace/demo";
    in.app_launch_inflight = true;
    in.steady_now_ns = 10 * kNsPerSec;
    host.sync(in);
    REQUIRE(host.launch_log().should_show_content_bar());

    in.app_launch_inflight = false;
    in.managed_run_id = "existing";
    in.managed_run_state = "running";
    in.steady_now_ns = 11 * kNsPerSec;
    host.sync(in);
    CHECK(host.launch_log().launch_start_ns() == 10 * kNsPerSec);
    in.app_launch_without_child = "";
    host.sync(in);
    CHECK_FALSE(host.launch_log().has_launch());
    CHECK_FALSE(host.launch_log().ended());

    in.app_launch_without_child.reset();
    host.sync(in);
    CHECK(host.launch_log().launch_start_ns() == 11 * kNsPerSec);

    host.reset();
    in.managed_run_id.clear();
    in.managed_run_state.clear();
    in.app_launch_inflight = true;
    host.sync(in);
    in.workspace_dir = "/workspace/other";
    in.app_launch_inflight = false;
    host.sync(in);
    CHECK_FALSE(host.launch_log().has_launch());
    CHECK_FALSE(host.launch_log().ended());

    in.app_launch_inflight = true;
    host.sync(in);
    in.workspace_dir = "/workspace/demo";
    in.steady_now_ns = 12 * kNsPerSec;
    host.sync(in);
    REQUIRE(host.launch_log().should_show_content_bar());
    in.app_launch_inflight = false;
    in.app_launch_owns_managed_run = true;
    in.managed_run_id = "created";
    in.managed_run_state = "starting";
    in.steady_now_ns = 13 * kNsPerSec;
    host.sync(in);
    CHECK(host.launch_log().launch_start_ns() == 12 * kNsPerSec);
}

TEST_CASE("AliveHost: a workspace change retires an adopted launch before the first step") {
    AliveHost host;
    AliveHostFrameInput in;
    in.workspace_dir = "/workspace/first";
    in.steady_now_ns = 10 * kNsPerSec;
    in.app_launch_inflight = true;
    host.sync(in);
    in.app_launch_inflight = false;
    in.app_launch_owns_managed_run = true;
    in.managed_run_id = in.attached_managed_run_id = "train";
    in.managed_run_state = "running";
    in.live_step = 50;
    in.attached = in.producer_alive = true;
    host.sync(in);
    REQUIRE(host.launch_log().should_show_content_bar());
    CHECK(host.launch_log().launch_start_ns() == 10 * kNsPerSec);
    CHECK_FALSE(host.launch_log().first_step_arrived());

    in.workspace_dir = "/workspace/destination";
    in.steady_now_ns = 11 * kNsPerSec;
    in.app_launch_owns_managed_run = false;
    in.managed_run_id.clear();
    in.managed_run_state.clear();
    in.attached_managed_run_id.clear();
    in.attached = in.producer_alive = false;
    in.live_step.reset();
    in.app_launch_inflight = true;
    host.sync(in);
    CHECK(host.launch_log().launch_start_ns() == in.steady_now_ns);
    in.app_launch_inflight = false;
    in.app_launch_without_child = "";
    host.sync(in);
    CHECK_FALSE(host.launch_log().has_launch());
    CHECK_FALSE(host.launch_log().ended());

    in.app_launch_without_child.reset();
    in.steady_now_ns = 12 * kNsPerSec;
    in.app_launch_inflight = true;
    host.sync(in);
    in.app_launch_inflight = false;
    in.app_launch_owns_managed_run = true;
    in.managed_run_id = in.attached_managed_run_id = "train";
    in.managed_run_state = "running";
    in.live_step = 7;
    in.attached = in.producer_alive = true;
    host.sync(in);
    CHECK_FALSE(host.launch_log().first_step_arrived());
    in.live_step = 8;
    host.sync(in);
    CHECK(host.launch_log().first_step_arrived());
    CHECK(host.launch_log().launch_start_ns() == 12 * kNsPerSec);
}

TEST_CASE("AliveHost: launch.tsv freezes after first step and mid-frame set_host_build_mode sync") {
    AliveHost& host = alive_host();
    host.reset();

    caliper_host::DeviceInfo mac_dev;
    mac_dev.kind = CALIPER_DEV_METAL;
    mac_dev.name = "Apple M4 Max";

    const fs::path tmp = fresh_test_dir("alive-host-launch-tsv-freeze");
    const fs::path launch_tsv = tmp / "launch.tsv";

    // 1. Same-chunk and subsequent-poll launch.tsv immutability after launch.first_step.
    // Launch spans 10.0 s .. 15.0 s (5.0 s total); post-step rows arrive +300 s later
    // inside the very same initial chunk with new WGSL program IDs.
    const std::string initial_tsv =
        "launch.python\tready\t10000000000\t10500000000\t-1\t700\t1\n"
        "launch.device_warmup\tmps\t11000000000\t12500000000\t-1\t700\t1\n"
        "run.compile\tprog_initial\t13000000000\t13500000000\t-1\t700\t1\n"
        "run.install\tprog_initial\t13500000000\t14000000000\t-1\t700\t1\n"
        "launch.first_step\tstep=1\t14500000000\t15000000000\t1\t700\t1\n"
        "run.warmup\tmps\t315000000000\t315500000000\t42\t700\t1\n"
        "run.compile\tprog_late_a\t315500000000\t316000000000\t42\t700\t1\n"
        "run.install\tprog_late_a\t316000000000\t316500000000\t42\t700\t1\n"
        "run.inventory\tprog_late_a,prog_late_b\t316500000000\t317000000000\t42\t700\t1\n";
    write_bytes(launch_tsv, initial_tsv);

    AliveHostFrameInput tsv_in;
    tsv_in.steady_now_ns = 15 * kNsPerSec;
    tsv_in.wall_now_ns = 1'765'000'000LL * kNsPerSec;
    tsv_in.renderer_name = "metal";
    tsv_in.device = &mac_dev;
    tsv_in.workspace_dir = (tmp / "ws-tsv").u8string();
    tsv_in.app_launch_inflight = false;
    tsv_in.managed_run_id = "run-tsv-freeze-1";
    tsv_in.managed_run_state = "running";
    tsv_in.load_log_path = launch_tsv.u8string();
    tsv_in.attached = true;
    tsv_in.producer_alive = true;
    tsv_in.live_run_state = "running";
    tsv_in.live_step = 1;
    tsv_in.live_views = {ObservedLiveView{"loss", 1, 1, 0, std::nullopt}};
    host.sync(tsv_in);

    REQUIRE(host.launch_log().has_launch());
    REQUIRE(host.launch_log().first_step_arrived());
    REQUIRE(host.launch_log().complete());
    CHECK_FALSE(host.launch_log().should_show_content_bar());
    CHECK(host.launch_log().launch_start_ns() == 10'000'000'000LL);
    CHECK(host.launch_log().total_elapsed_seconds(320 * kNsPerSec) == doctest::Approx(5.0));
    CHECK(host.launch_log().one_line_summary(320 * kNsPerSec) == "First step ready \xC2\xB7 5.0 s");

    const LaunchStageEntry& warmup_s1 = host.launch_log().stage(LaunchStageKey::device_warmup);
    CHECK(warmup_s1.state == LaunchStageState::done);
    CHECK(warmup_s1.detail.empty());
    CHECK(warmup_s1.start_ns == 11'000'000'000LL);
    CHECK(warmup_s1.end_ns == 12'500'000'000LL);

    const LaunchStageEntry& gpu_s1 = host.launch_log().stage(LaunchStageKey::gpu_programs);
    CHECK(gpu_s1.state == LaunchStageState::done);
    CHECK(gpu_s1.detail == "1 program");
    CHECK(gpu_s1.start_ns == 13'000'000'000LL);
    CHECK(gpu_s1.end_ns == 14'000'000'000LL);

    const LaunchStageEntry& first_step_s1 = host.launch_log().stage(LaunchStageKey::first_step);
    CHECK(first_step_s1.state == LaunchStageState::done);
    CHECK(first_step_s1.detail == "step 1");
    CHECK(first_step_s1.start_ns == 14'500'000'000LL);
    CHECK(first_step_s1.end_ns == 15'000'000'000LL);

    const auto frozen_stages = host.launch_log().stages();
    const std::uint64_t frozen_offset = host.launch_log().file_offset();
    CHECK(frozen_offset == initial_tsv.size());

    // Append additional post-step rows and run a subsequent AliveHost::sync frame.
    append_bytes(launch_tsv,
                 "run.warmup\tmps\t615000000000\t615500000000\t99\t700\t1\n"
                 "run.compile\tprog_late_c\t615500000000\t616000000000\t99\t700\t1\n"
                 "run.install\tprog_late_c\t616000000000\t616500000000\t99\t700\t1\n"
                 "run.inventory\tprog_late_c,prog_late_d\t616500000000\t617000000000\t99\t700\t1\n");

    tsv_in.steady_now_ns = 620 * kNsPerSec;
    tsv_in.wall_now_ns += 605 * kNsPerSec;
    tsv_in.live_step = 99;
    tsv_in.live_views = {ObservedLiveView{"loss", 99, 99, 0, std::nullopt}};
    host.sync(tsv_in);

    // AliveHost::sync must not poll launch.tsv again once first_step_arrived() is true.
    CHECK(host.launch_log().file_offset() == frozen_offset);
    CHECK(host.launch_log().launch_start_ns() == 10'000'000'000LL);
    CHECK(host.launch_log().total_elapsed_seconds(620 * kNsPerSec) == doctest::Approx(5.0));
    CHECK(host.launch_log().one_line_summary(620 * kNsPerSec) == "First step ready \xC2\xB7 5.0 s");
    for (std::size_t i = 0; i < LaunchLog::kStageCount; ++i) {
        CHECK(host.launch_log().stages()[i].state == frozen_stages[i].state);
        CHECK(host.launch_log().stages()[i].label == frozen_stages[i].label);
        CHECK(host.launch_log().stages()[i].detail == frozen_stages[i].detail);
        CHECK(host.launch_log().stages()[i].start_ns == frozen_stages[i].start_ns);
        CHECK(host.launch_log().stages()[i].end_ns == frozen_stages[i].end_ns);
    }

    // Direct ingest_tsv_line after first_step_arrived still returns true for well-formed 7-column rows
    // without mutating launch_start_ns or any stage.
    CHECK(host.launch_log().ingest_tsv_line("run.compile\tprog_late_e\t5000000000\t5500000000\t100\t700\t1"));
    CHECK(host.launch_log().launch_start_ns() == 10'000'000'000LL);
    CHECK(host.launch_log().total_elapsed_seconds(620 * kNsPerSec) == doctest::Approx(5.0));
    for (std::size_t i = 0; i < LaunchLog::kStageCount; ++i) {
        CHECK(host.launch_log().stages()[i].state == frozen_stages[i].state);
        CHECK(host.launch_log().stages()[i].label == frozen_stages[i].label);
        CHECK(host.launch_log().stages()[i].detail == frozen_stages[i].detail);
        CHECK(host.launch_log().stages()[i].start_ns == frozen_stages[i].start_ns);
        CHECK(host.launch_log().stages()[i].end_ns == frozen_stages[i].end_ns);
    }

    // 2. Mid-frame set_host_build_mode(true/false) after AliveHost::sync (bar:build click in BlueprintPage::draw).
    host.reset();
    HeadlessImGuiHarness ui;
    const ImRect work_area(ImVec2(0.0f, 48.0f), ImVec2(1280.0f, 770.0f));

    AliveHostFrameInput build_in;
    build_in.steady_now_ns = 20 * kNsPerSec;
    build_in.wall_now_ns = 1'765'000'020LL * kNsPerSec;
    build_in.renderer_name = "metal";
    build_in.device = &mac_dev;
    build_in.workspace_dir = (tmp / "ws-midframe").u8string();
    build_in.build_mode = false;
    build_in.app_launch_inflight = true;
    build_in.managed_run_id = "run-midframe-build-1";
    build_in.managed_run_state = "starting";
    build_in.attached = true;
    build_in.live_pending = true;
    build_in.producer_alive = false;
    host.sync(build_in);

    REQUIRE(host.launch_log().has_launch());
    REQUIRE(host.launch_log().should_show_content_bar());
    CHECK_FALSE(host.build_mode());

    // Enter Build Mode mid-frame after AliveHost::sync: zero vertices and zero alive:launch-details items.
    set_host_build_mode(true);
    CHECK(host.build_mode());
    std::map<std::string, ImRect> enter_build_items;
    ui.frame([&]() {
        draw_host_launch_log_overlay(work_area, &enter_build_items);
    });
    CHECK(enter_build_items.empty());
    CHECK(enter_build_items.count("alive:launch-details") == 0);
    REQUIRE(ImGui::GetDrawData() != nullptr);
    CHECK(ImGui::GetDrawData()->TotalVtxCount == 0);

    // Sync with build_mode=true, then exit Build Mode mid-frame: immediate same-frame overlay restoration.
    build_in.steady_now_ns = 21 * kNsPerSec;
    build_in.wall_now_ns += 1 * kNsPerSec;
    build_in.build_mode = true;
    host.sync(build_in);
    CHECK(host.build_mode());

    set_host_build_mode(false);
    CHECK_FALSE(host.build_mode());
    std::map<std::string, ImRect> exit_build_items;
    ui.frame([&]() {
        draw_host_launch_log_overlay(work_area, &exit_build_items);
    });
    REQUIRE(exit_build_items.count("alive:launch-details") == 1);
    const ImRect& restored_bb = exit_build_items.at("alive:launch-details");
    CHECK(restored_bb.GetWidth() > 0.0f);
    CHECK(restored_bb.GetHeight() > 0.0f);
    REQUIRE(ImGui::GetDrawData() != nullptr);
    CHECK(ImGui::GetDrawData()->TotalVtxCount > 0);

    CHECK(ui.errors.empty());
    host.reset();

    std::error_code ec;
    fs::remove_all(tmp, ec);
}
