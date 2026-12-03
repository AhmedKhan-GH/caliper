#include <doctest/doctest.h>

#include "caliper_codes.gen.h"
#include "ui_piece/ui_anim.h"
#include "ui_piece/ui_limits.h"
#include "ui_piece/ui_vm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

class CaptureBackend : public caliper_ui::UiBackend {
public:
    std::vector<std::string> texts;

    void text(std::string_view content, bool /*muted*/, bool /*mono*/) override {
        texts.emplace_back(content);
    }
    bool button(std::string_view /*label*/, float /*width*/, float /*height*/) override {
        return false;
    }
    std::pair<double, bool> slider(std::string_view /*label*/, double value, double /*min_v*/, double /*max_v*/) override {
        return {value, false};
    }
    std::pair<bool, bool> checkbox(std::string_view /*label*/, bool value) override {
        return {value, false};
    }
    bool plot_begin(std::string_view /*title*/, const caliper_ui::UiPlotOptions& /*opts*/) override {
        return false;
    }
    void plot_line(std::string_view /*label*/, const double* /*xs*/, const double* /*ys*/, std::size_t /*count*/) override {}
    void plot_finish() override {}
};

// Reference WGSL formulas from src/builder/programs/library/lib/easing/1.wgsl.
double ref_easing_smooth(double t) {
    const double x = std::clamp(t, 0.0, 1.0);
    return x * x * (3.0 - 2.0 * x);
}

double ref_easing_out_cubic(double t) {
    const double x = 1.0 - std::clamp(t, 0.0, 1.0);
    return 1.0 - x * x * x;
}

}  // namespace

TEST_CASE("ui_anim: easing curves match WGSL easing@1 exactly") {
    const double samples[] = {-0.5, 0.0, 0.05, 0.1, 0.25, 0.37, 0.5, 0.63, 0.75, 0.9, 1.0, 1.5};
    for (double t : samples) {
        CHECK(caliper_ui::eval_easing_smooth(t) == doctest::Approx(ref_easing_smooth(t)).epsilon(1e-12));
        CHECK(caliper_ui::eval_easing_out_cubic(t) == doctest::Approx(ref_easing_out_cubic(t)).epsilon(1e-12));
        CHECK(caliper_ui::eval_easing_linear(t) == doctest::Approx(std::clamp(t, 0.0, 1.0)).epsilon(1e-12));
        CHECK(caliper_ui::eval_anim_curve(caliper_ui::AnimCurve::Smooth, t) ==
              doctest::Approx(ref_easing_smooth(t)).epsilon(1e-12));
        CHECK(caliper_ui::eval_anim_curve(caliper_ui::AnimCurve::OutCubic, t) ==
              doctest::Approx(ref_easing_out_cubic(t)).epsilon(1e-12));
        CHECK(caliper_ui::eval_anim_curve(caliper_ui::AnimCurve::Linear, t) ==
              doctest::Approx(std::clamp(t, 0.0, 1.0)).epsilon(1e-12));
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    CHECK(caliper_ui::eval_easing_smooth(nan) == 0.0);
    CHECK(caliper_ui::eval_easing_out_cubic(nan) == 0.0);
    CHECK(caliper_ui::eval_easing_linear(nan) == 0.0);
    CHECK(caliper_ui::eval_easing_smooth(-inf) == 0.0);
    CHECK(caliper_ui::eval_easing_out_cubic(-inf) == 0.0);
    CHECK(caliper_ui::eval_easing_smooth(inf) == 1.0);
    CHECK(caliper_ui::eval_easing_out_cubic(inf) == 1.0);
}

TEST_CASE("ui_anim: mount, easing, mid-flight retargeting, and epsilon deadband") {
    caliper_ui::UiAnimTable tbl(16);

    // First call without `from` mounts directly at target and starts settled.
    tbl.begin_frame(0.1);
    CHECK(tbl.value("x", 50.0) == doctest::Approx(50.0));
    CHECK(tbl.is_settled("x"));
    CHECK(tbl.all_settled_recent());
    CHECK(tbl.all_settled_current_frame());

    // Sub-epsilon jitter keeps channel settled without restarting motion.
    tbl.begin_frame(0.1);
    CHECK(tbl.value("x", 50.00005) == doctest::Approx(50.0));
    CHECK(tbl.is_settled("x"));

    // First call with `from` initializes at `from` and eases toward target on later frames.
    caliper_ui::AnimOptions smooth_opts;
    smooth_opts.duration = 0.4;
    smooth_opts.curve = caliper_ui::AnimCurve::Smooth;
    smooth_opts.from = 0.0;

    tbl.begin_frame(0.1);
    CHECK(tbl.value("s", 100.0, smooth_opts) == doctest::Approx(0.0));
    CHECK_FALSE(tbl.is_settled("s"));
    CHECK_FALSE(tbl.all_settled_recent());
    CHECK_FALSE(tbl.all_settled_current_frame());

    // Repeated call in the same frame does not advance dt twice.
    CHECK(tbl.value("s", 100.0, smooth_opts) == doctest::Approx(0.0));

    for (int step = 1; step <= 4; ++step) {
        tbl.begin_frame(0.1);
        const double v = tbl.value("s", 100.0, smooth_opts);
        const double expected = 100.0 * ref_easing_smooth(static_cast<double>(step) * 0.25);
        CHECK(v == doctest::Approx(expected).epsilon(1e-12));
        if (step < 4) {
            CHECK_FALSE(tbl.is_settled("s"));
        } else {
            CHECK(tbl.is_settled("s"));
            CHECK(v == doctest::Approx(100.0));
        }
    }

    // Mid-flight retargeting starts smoothly from the current interpolated value.
    caliper_ui::AnimOptions lin_opts;
    lin_opts.duration = 0.5;
    lin_opts.curve = caliper_ui::AnimCurve::Linear;

    tbl.begin_frame(0.1);
    CHECK(tbl.value("m", 0.0, lin_opts) == doctest::Approx(0.0));
    CHECK(tbl.is_settled("m"));

    // Retarget 0 -> 100: frame 1 advances to 20, frame 2 advances to 40.
    tbl.begin_frame(0.1);
    CHECK(tbl.value("m", 100.0, lin_opts) == doctest::Approx(20.0));
    CHECK_FALSE(tbl.is_settled("m"));

    tbl.begin_frame(0.1);
    CHECK(tbl.value("m", 100.0, lin_opts) == doctest::Approx(40.0));
    CHECK_FALSE(tbl.is_settled("m"));

    // Mid-flight retarget 40 -> 0 over 0.5 s: frame advances 0.1 s -> 40 + (0 - 40) * 0.2 = 32.
    tbl.begin_frame(0.1);
    CHECK(tbl.value("m", 0.0, lin_opts) == doctest::Approx(32.0));
    CHECK_FALSE(tbl.is_settled("m"));

    for (int k = 2; k <= 5; ++k) {
        tbl.begin_frame(0.1);
        const double v = tbl.value("m", 0.0, lin_opts);
        CHECK(v == doctest::Approx(40.0 * (1.0 - 0.2 * static_cast<double>(k))).epsilon(1e-12));
    }
    CHECK(tbl.is_settled("m"));
    CHECK(tbl.all_settled_current_frame());
}

TEST_CASE("ui_anim: channel cap LRU eviction and unsettled count integrity") {
    caliper_ui::UiAnimTable tbl(4);
    caliper_ui::AnimOptions opts;
    opts.duration = 1.0;
    opts.from = 0.0;

    tbl.begin_frame(0.1);
    (void)tbl.value("a", 10.0, opts);
    (void)tbl.value("b", 10.0, opts);
    (void)tbl.value("c", 10.0, opts);
    (void)tbl.value("d", 10.0, opts);
    CHECK(tbl.size() == 4);
    CHECK_FALSE(tbl.is_settled("a"));
    CHECK_FALSE(tbl.all_settled_current_frame());

    // Touch "a" to refresh it so "b" becomes least-recently-used.
    tbl.begin_frame(0.1);
    const double a_val = tbl.value("a", 10.0, opts);
    CHECK(a_val > 0.0);
    // Inserting "e" evicts "b" (oldest), keeping "a", "c", "d", "e".
    (void)tbl.value("e", 10.0, opts);
    CHECK(tbl.size() == 4);
    CHECK(tbl.is_settled("b"));       // evicted -> treated as settled / absent
    CHECK_FALSE(tbl.is_settled("a")); // refreshed -> preserved mid-flight
    CHECK_FALSE(tbl.is_settled("e"));

    // Evicting every unsettled channel restores unsettled counters cleanly.
    caliper_ui::AnimOptions snap;
    snap.duration = 0.0;
    tbl.begin_frame(0.1);
    (void)tbl.value("s1", 1.0, snap);
    (void)tbl.value("s2", 2.0, snap);
    (void)tbl.value("s3", 3.0, snap);
    (void)tbl.value("s4", 4.0, snap);
    CHECK(tbl.size() == 4);
    CHECK(tbl.all_settled_current_frame());
    CHECK(tbl.all_settled_recent());
}

TEST_CASE("ui_anim: non-finite target, duration, from, epsilon, and dt clamp safely") {
    caliper_ui::UiAnimTable tbl(16);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    tbl.begin_frame(nan);
    const double v0 = tbl.value("bad", nan);
    CHECK(std::isfinite(v0));
    CHECK(v0 == 0.0);
    CHECK(tbl.is_settled("bad"));

    // Valid target, then non-finite target must not corrupt channel.
    caliper_ui::AnimOptions opts;
    opts.duration = 0.5;
    opts.curve = caliper_ui::AnimCurve::OutCubic;
    tbl.begin_frame(0.1);
    const double v1 = tbl.value("bad", 20.0, opts);
    CHECK(std::isfinite(v1));
    CHECK(v1 == doctest::Approx(20.0 * ref_easing_out_cubic(0.2)).epsilon(1e-12));

    tbl.begin_frame(-0.5);
    const double v2 = tbl.value("bad", inf, opts);
    CHECK(std::isfinite(v2));
    CHECK(v2 == doctest::Approx(v1).epsilon(1e-12));

    // Non-finite duration snaps cleanly to finite target without NaN or hang.
    caliper_ui::AnimOptions inf_dur;
    inf_dur.duration = inf;
    inf_dur.epsilon = nan;
    tbl.begin_frame(inf);
    const double v3 = tbl.value("bad", 50.0, inf_dur);
    CHECK(std::isfinite(v3));
    CHECK(v3 == doctest::Approx(50.0));
    CHECK(tbl.is_settled("bad"));
}

TEST_CASE("ui_anim: Luau VM integration, strict types, vec2, canvas scope, and UiFrameResult::anim_settled") {
    // Reject invalid curve literal in strict type-check.
    {
        const auto bad_curve = caliper_ui::check_and_compile_ui_piece(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local _v = anim.value("x", 1.0, { curve = "bounce" })
    end,
}
)luau");
        CHECK_FALSE(bad_curve.ok());
        CHECK(bad_curve.diagnostic.code == caliper_codes::kPieceUiTypeError);
    }

    // Calling anim.value outside draw(ctx) fails with program.ui_error.
    {
        caliper_ui::UiVm vm;
        const bool loaded = vm.load(R"luau(
--!strict
local _bad = anim.value("outside", 1.0)
return {
    draw = function(_ctx: UiContext): ()
        ui.text(tostring(_bad))
    end,
}
)luau");
        CHECK_FALSE(loaded);
        CHECK(vm.diagnostic().code == caliper_codes::kProgramUiError);
    }

    // End-to-end Luau script exercising anim.value, anim.vec2, anim.settled, and canvas scope.
    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local mode = state.get("mode")
        local target = if mode == 1 then 100.0 else 0.0
        local settled_before = anim.settled()
        local x_smooth = anim.value("s", target, { duration = 0.25, curve = "smooth" })
        local vx, vy = anim.vec2("p", target, target * 2.0, { duration = 0.25, curve = "out_cubic" })

        canvas.begin("motion", 200, 100)
        local c_val = anim.value("lin", target, { duration = 0.25, curve = "linear" })
        canvas.circle_filled(vx, vy * 0.5, 4.0, theme.accent)
        canvas.finish()

        local settled_after = anim.settled()
        local settled_p = anim.settled("p")
        ui.text(string.format("%.6f|%.6f|%.6f|%.6f|%s|%s|%s",
            x_smooth, vx, vy, c_val,
            tostring(settled_before), tostring(settled_after), tostring(settled_p)))
    end,
}
)luau";

    caliper_ui::UiVm vm_a;
    caliper_ui::UiVm vm_b;
    caliper_ui::UiFrameLimits lim;
    lim.max_anim_channels = 64;
    REQUIRE(vm_a.load(src, lim));
    REQUIRE(vm_b.load(src, lim));

    auto run_sequence = [&](caliper_ui::UiVm& vm, std::vector<std::string>& log, std::vector<bool>& settled_log) {
        CaptureBackend backend;
        caliper_ui::UiFrameInput in;
        in.panel_id = "p1";
        in.width = 320.0f;
        in.height = 240.0f;
        in.dt = 0.05f;  // exact 5 steps for 0.25 s duration

        // Frame 0: mount at mode=0 -> settled immediately.
        in.frame = 0;
        in.states = {{"mode", 0}};
        auto r0 = vm.frame(in, backend);
        REQUIRE_MESSAGE(r0.ok(), r0.error.message);
        CHECK(r0.anim_settled);
        log.push_back(backend.texts.back());
        settled_log.push_back(r0.anim_settled);

        // Frames 1..5: mode=1 -> transitions from 0 to 100 over 0.25 s.
        in.states = {{"mode", 1}};
        for (int f = 1; f <= 5; ++f) {
            in.frame = static_cast<std::uint64_t>(f);
            auto rf = vm.frame(in, backend);
            REQUIRE_MESSAGE(rf.ok(), rf.error.message);
            log.push_back(backend.texts.back());
            settled_log.push_back(rf.anim_settled);
        }

        // Frame 6: stays settled.
        in.frame = 6;
        auto r6 = vm.frame(in, backend);
        REQUIRE_MESSAGE(r6.ok(), r6.error.message);
        log.push_back(backend.texts.back());
        settled_log.push_back(r6.anim_settled);
    };

    std::vector<std::string> log_a, log_b;
    std::vector<bool> settled_a, settled_b;
    run_sequence(vm_a, log_a, settled_a);
    run_sequence(vm_b, log_b, settled_b);

    // Determinism: identical across independent VMs.
    CHECK(log_a == log_b);
    CHECK(settled_a == settled_b);

    REQUIRE(settled_a.size() == 7);
    CHECK(settled_a[0] == true);
    CHECK(settled_a[1] == false);
    CHECK(settled_a[2] == false);
    CHECK(settled_a[3] == false);
    CHECK(settled_a[4] == false);
    CHECK(settled_a[5] == true);
    CHECK(settled_a[6] == true);

    // Verify exact mid-flight values on frame 2 (t = 2 * double(0.05f) / 0.25).
    const double t2 = (2.0 * static_cast<double>(0.05f)) / 0.25;
    char expected_f2[160];
    std::snprintf(
        expected_f2,
        sizeof expected_f2,
        "%.6f|%.6f|%.6f|%.6f|false|false|false",
        100.0 * ref_easing_smooth(t2),
        100.0 * ref_easing_out_cubic(t2),
        200.0 * ref_easing_out_cubic(t2),
        100.0 * t2);
    CHECK(log_a[2] == expected_f2);
}

TEST_CASE("ui_anim: untouched channel clears settle status on subsequent frame") {
    caliper_ui::UiVm vm;
    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local show = state.get("show")
        if show == 1 then
            local _v = anim.value("ephemeral", 100.0, { from = 0.0, duration = 1.0 })
        end
        ui.text(tostring(anim.settled()))
    end,
}
)luau";
    REQUIRE(vm.load(src));
    CaptureBackend backend;
    caliper_ui::UiFrameInput in;
    in.dt = 1.0f / 60.0f;

    // Frame 1: ephemeral created mid-flight -> unsettled.
    in.states = {{"show", 1}};
    auto r1 = vm.frame(in, backend);
    REQUIRE(r1.ok());
    CHECK_FALSE(r1.anim_settled);
    CHECK(backend.texts.back() == "false");

    // Frame 2: ephemeral omitted -> current frame has no active unsettled channels,
    // while anim.settled() still sees previous-frame unsettled state.
    in.states = {{"show", 0}};
    auto r2 = vm.frame(in, backend);
    REQUIRE(r2.ok());
    CHECK(r2.anim_settled);
    CHECK(backend.texts.back() == "false");

    // Frame 3: ephemeral was not touched in current or previous frame -> anim.settled() is true.
    auto r3 = vm.frame(in, backend);
    REQUIRE(r3.ok());
    CHECK(r3.anim_settled);
    CHECK(backend.texts.back() == "true");
}

TEST_CASE("ui_anim: is_settled rejects empty or oversized ids early and supports max-length ids") {
    caliper_ui::UiAnimTable tbl(16);
    caliper_ui::AnimOptions opts;
    opts.duration = 1.0;
    opts.from = 0.0;

    tbl.begin_frame(0.1);
    const std::string max_id(caliper_ui::limits::kInputTextBytesMax, 'k');
    const std::string over_id(caliper_ui::limits::kInputTextBytesMax + 1, 'x');
    const std::string huge_id(caliper_ui::limits::kInputTextBytesMax * 16, 'z');

    CHECK(tbl.is_settled(""));
    CHECK(tbl.is_settled(over_id));
    CHECK(tbl.is_settled(huge_id));

    (void)tbl.vec2(max_id, 10.0, 20.0, opts);
    CHECK_FALSE(tbl.is_settled(max_id));

    // Verify Luau anim.settled("") and oversized strings return true without error or unbounded allocation.
    caliper_ui::UiVm vm;
    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local s_empty = anim.settled("")
        local s_over = anim.settled(string.rep("x", 5000))
        ui.text(tostring(s_empty) .. "|" .. tostring(s_over))
    end,
}
)luau";
    REQUIRE(vm.load(src));
    CaptureBackend backend;
    caliper_ui::UiFrameInput in;
    in.dt = 1.0f / 60.0f;
    auto res = vm.frame(in, backend);
    REQUIRE_MESSAGE(res.ok(), res.error.message);
    CHECK(res.anim_settled);
    CHECK(backend.texts.back() == "true|true");
}

TEST_CASE("ui_anim: full channel table updates within single-panel guard and evicts LRU") {
    constexpr std::size_t kCap = caliper_ui::limits::kAnimChannelsMax;
    caliper_ui::UiAnimTable tbl(kCap);
    caliper_ui::AnimOptions opts;
    opts.duration = 0.5;
    opts.curve = caliper_ui::AnimCurve::OutCubic;
    opts.from = 0.0;

    std::vector<std::string> keys;
    keys.reserve(kCap);
    for (std::size_t i = 0; i < kCap; ++i) {
        keys.push_back("ch_" + std::to_string(i));
    }

    tbl.begin_frame(1.0 / 60.0);
    for (std::size_t i = 0; i < kCap; ++i) {
        (void)tbl.value(keys[i], 100.0, opts);
    }
    CHECK(tbl.size() == kCap);
    CHECK_FALSE(tbl.all_settled_current_frame());

    // Measure one active frame update across all channels at the configured cap.
    const auto t0 = std::chrono::steady_clock::now();
    tbl.begin_frame(1.0 / 60.0);
    double checksum = 0.0;
    for (std::size_t i = 0; i < kCap; ++i) {
        checksum += tbl.value(keys[i], 100.0, opts);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    INFO("channel cap=" << kCap << " active update elapsed_ms=" << elapsed_ms);
    CHECK(checksum > 0.0);
    CHECK(elapsed_ms < 100.0);

    // Inserting one more channel evicts the least-recently-used channel (keys[0]).
    (void)tbl.value("overflow_channel", 50.0, opts);
    CHECK(tbl.size() == kCap);
    CHECK(tbl.is_settled(keys[0]));
    CHECK_FALSE(tbl.is_settled(keys[kCap - 1]));
    CHECK_FALSE(tbl.is_settled("overflow_channel"));
}
