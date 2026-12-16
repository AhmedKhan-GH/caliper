// test_audio_engine.cpp: Deterministic headless tests for desktop miniaudio
// AudioEngine, monotonic sub-period clock, sanitization, and thread safety.
#include <doctest/doctest.h>

#include "audio/audio_engine.h"
#include "audio/audio_gate.h"
#include "env_gen.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace caliper_audio;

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

std::shared_ptr<const AudioClipData> make_tone_clip(std::uint32_t sample_rate,
                                                    std::uint32_t channels,
                                                    std::uint64_t frames,
                                                    float freq_hz = 440.0f) {
    auto clip = std::make_shared<AudioClipData>();
    clip->sample_rate = sample_rate;
    clip->channels = channels;
    clip->frames = frames;
    clip->samples.resize(static_cast<std::size_t>(frames) * channels);
    constexpr float kTwoPi = 6.28318530717958647692f;
    for (std::uint64_t i = 0; i < frames; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sample_rate);
        const float left = 0.5f * std::sin(kTwoPi * freq_hz * t);
        if (channels == 1u) {
            clip->samples[static_cast<std::size_t>(i)] = left;
        } else {
            const float right = 0.25f * std::cos(kTwoPi * freq_hz * t);
            clip->samples[static_cast<std::size_t>(i) * 2u] = left;
            clip->samples[static_cast<std::size_t>(i) * 2u + 1u] = right;
        }
    }
    return clip;
}

// Waits until `pred` holds. A wait that does not end gets the long test notice.
template <typename Pred>
void wait_until(Pred&& pred) {
    while (!pred()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));   // a poll slice
    }
}

// Waits until the device ran `n` more callbacks. The null backend calls back also while the
// transport is paused.
void wait_callbacks(const AudioEngine& engine, std::uint64_t n) {
    const std::uint64_t before = engine.callback_count();
    wait_until([&] { return engine.callback_count() >= before + n; });
}

}  // namespace

TEST_SUITE("audio_engine") {

TEST_CASE("off-by-default zero-init check when CALIPER_AUDIO is unset or 0") {
    EnvGuard audio_env(caliper_env::kAudio);
    EnvGuard backend_env(caliper_env::kAudioBackend);
    backend_env.set("null");

    for (const char* mode : {static_cast<const char*>(nullptr), "0"}) {
        if (mode) audio_env.set(mode);
        else audio_env.unset();

        CHECK_FALSE(caliper_audio::enabled());
        AudioEngine engine;
        auto clip = make_tone_clip(16000, 1, 16000);

        CHECK_FALSE(engine.set_clip(clip));
        CHECK_FALSE(engine.play());
        CHECK_FALSE(engine.seek(0.25));
        CHECK_FALSE(engine.device_initialized());
        CHECK_FALSE(engine.playing());
        CHECK(engine.callback_count() == 0);
        CHECK(engine.position() == 0.0);
        CHECK(engine.duration() == 0.0);
        engine.pause();
        engine.shutdown();
        CHECK_FALSE(engine.device_initialized());
    }
}

TEST_CASE("bounded sub-period monotonic clock formula matches Audacity specification") {
    ClockSnapshot snap{};
    snap.clip_sample_rate = 16000;
    snap.clip_total_frames = 32000;  // 2.0 s
    snap.dev_sample_rate = 48000;
    snap.dev_period_frames = 480;    // 10 ms period
    snap.latency_frames = 160;       // 10 ms at 16 kHz
    snap.consumed_frames = 16160;    // audible = 16000 frames = 1.0 s
    snap.callback_t_ns = 1'000'000'000LL;
    snap.playing = true;

    CHECK(compute_bounded_clock_raw(snap, snap.callback_t_ns) == doctest::Approx(1.0));
    CHECK(compute_bounded_clock_raw(snap, snap.callback_t_ns + 5'000'000LL) == doctest::Approx(1.005));
    // Negative delta clamps to 0.
    CHECK(compute_bounded_clock_raw(snap, snap.callback_t_ns - 50'000'000LL) == doctest::Approx(1.0));
    // 5 second backend stall clamps to 2 * period (20 ms).
    CHECK(compute_bounded_clock_raw(snap, snap.callback_t_ns + 5'000'000'000LL) == doctest::Approx(1.020));

    // Latency underflow clamps to 0.
    ClockSnapshot start_snap = snap;
    start_snap.consumed_frames = 80;
    CHECK(compute_bounded_clock_raw(start_snap, start_snap.callback_t_ns) == doctest::Approx(0.0));

    // Near-EOF clamps to exact clip duration.
    ClockSnapshot eof_snap = snap;
    eof_snap.consumed_frames = 32000;
    eof_snap.latency_frames = 0;
    CHECK(compute_bounded_clock_raw(eof_snap, eof_snap.callback_t_ns + 50'000'000LL) == doctest::Approx(2.0));
}

TEST_CASE("deterministic PCM sanitization, clamping, upmix, and EOF zero-fill") {
    auto mono = std::make_shared<AudioClipData>();
    mono->sample_rate = 16000;
    mono->channels = 1;
    mono->frames = 6;
    mono->samples = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        2.75f,
        -3.5f,
        0.25f,
    };

    float out[16];
    std::fill(std::begin(out), std::end(out), 99.0f);
    const RenderStats stats = render_pcm_stereo(mono.get(), 0, out, 8);
    CHECK(stats.frames_consumed == 6);
    CHECK(stats.non_finite_sanitized == 3);
    CHECK(stats.clamped_samples == 2);
    CHECK(stats.hit_eof);

    const float expected_mono[8] = {0.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.25f, 0.0f, 0.0f};
    for (int i = 0; i < 8; ++i) {
        CHECK(out[2 * i] == expected_mono[i]);
        CHECK(out[2 * i + 1] == expected_mono[i]);
    }

    auto stereo = std::make_shared<AudioClipData>();
    stereo->sample_rate = 44100;
    stereo->channels = 2;
    stereo->frames = 2;
    stereo->samples = {-2.0f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 4.0f};

    float sout[6];
    const RenderStats sstats = render_pcm_stereo(stereo.get(), 0, sout, 3);
    CHECK(sstats.frames_consumed == 2);
    CHECK(sstats.non_finite_sanitized == 1);
    CHECK(sstats.clamped_samples == 2);
    CHECK(sstats.hit_eof);
    CHECK(sout[0] == -1.0f);
    CHECK(sout[1] == 0.0f);
    CHECK(sout[2] == 0.5f);
    CHECK(sout[3] == 1.0f);
    CHECK(sout[4] == 0.0f);
    CHECK(sout[5] == 0.0f);
}

TEST_CASE("null backend lazy init, multi-rate mono/stereo playback, monotonic clock, seek, EOF, and shutdown") {
    EnvGuard audio_env(caliper_env::kAudio);
    EnvGuard backend_env(caliper_env::kAudioBackend);
    audio_env.set("1");
    backend_env.set("null");

    AudioEngine engine;
    auto clip16 = make_tone_clip(16000, 1, 32000);  // 2.0 s mono 16 kHz

    REQUIRE(engine.set_clip(clip16));
    // Lazy open: set_clip must not open the audio device.
    CHECK_FALSE(engine.device_initialized());
    CHECK(engine.duration() == doctest::Approx(2.0));
    CHECK(engine.position() == doctest::Approx(0.0));

    // Seek while paused before device open.
    CHECK(engine.seek(0.75));
    CHECK_FALSE(engine.device_initialized());
    CHECK(engine.position() == doctest::Approx(0.75));
    CHECK_FALSE(engine.seek(std::numeric_limits<double>::quiet_NaN()));
    CHECK_FALSE(engine.seek(std::numeric_limits<double>::infinity()));
    CHECK(engine.seek(-10.0));
    CHECK(engine.position() == doctest::Approx(0.0));
    CHECK(engine.seek(999.0));
    CHECK(engine.position() == doctest::Approx(2.0));
    CHECK(engine.seek(0.0));

    // First play initializes device lazily.
    REQUIRE(engine.play());
    CHECK(engine.device_initialized());
    CHECK(engine.device_sample_rate() == 16000);
    CHECK(engine.playing());

    wait_until([&] { return engine.callback_count() >= 3; });

    // Verify monotonic sub-period clock progression with zero backward steps across 200 queries.
    double prev = engine.position();
    for (int i = 0; i < 200; ++i) {
        const double cur = engine.position();
        CHECK(cur >= prev);
        CHECK(cur <= 2.0);
        prev = cur;
        if (i % 20 == 0) {
            wait_callbacks(engine, 1);   // the clock moves on between the groups of queries
        }
    }
    CHECK(prev > 0.0);

    // Seek while playing: forward and backward accuracy.
    REQUIRE(engine.seek(1.25));
    CHECK(engine.playing());
    CHECK(engine.position() >= 1.25);
    REQUIRE(engine.seek(0.25));
    CHECK(engine.playing());
    const double after_back_seek = engine.position();
    CHECK(after_back_seek >= 0.25);
    CHECK(after_back_seek < 0.75);

    // Pause freezes playhead.
    engine.pause();
    CHECK_FALSE(engine.playing());
    const double paused_pos = engine.position();
    wait_callbacks(engine, 2);   // the device keeps calling back while paused
    CHECK(engine.position() == doctest::Approx(paused_pos));

    // Mono <-> stereo hot-swap at same rate requires zero device reopens.
    const std::uint64_t reopens_before = engine.device_reopen_count();
    auto clip16_stereo = make_tone_clip(16000, 2, 16000);
    REQUIRE(engine.set_clip(clip16_stereo));
    CHECK(engine.device_reopen_count() == reopens_before);

    // Rate changes (44.1 kHz stereo, 48 kHz mono) reconfigure device cleanly.
    auto clip44 = make_tone_clip(44100, 2, 44100);
    REQUIRE(engine.set_clip(clip44));
    CHECK(engine.device_sample_rate() == 44100);
    CHECK(engine.device_reopen_count() == reopens_before + 1);

    auto clip48 = make_tone_clip(48000, 1, 48000);
    REQUIRE(engine.set_clip(clip48));
    CHECK(engine.device_sample_rate() == 48000);
    CHECK(engine.device_reopen_count() == reopens_before + 2);

    // Natural EOF auto-stop on short clip + clean replay from 0.0.
    auto short_clip = make_tone_clip(16000, 1, 1600);  // 0.10 s
    REQUIRE(engine.set_clip(short_clip, true));
    REQUIRE(engine.play());
    wait_until([&] { return !engine.playing(); });
    CHECK_FALSE(engine.playing());
    CHECK(engine.position() == doctest::Approx(0.10));

    // Calling play() at EOF restarts from 0.0 and reaches EOF again.
    REQUIRE(engine.play());
    wait_until([&] { return !engine.playing(); });
    CHECK_FALSE(engine.playing());
    CHECK(engine.position() == doctest::Approx(0.10));

    // Live non-finite and clamping sanitization in real-time audio callback.
    auto dirty = std::make_shared<AudioClipData>();
    dirty->sample_rate = 16000;
    dirty->channels = 2;
    dirty->frames = 1600;
    dirty->samples.resize(1600 * 2, 0.0f);
    for (std::size_t i = 0; i < 1600; ++i) {
        dirty->samples[i * 2] = (i % 4 == 0) ? std::numeric_limits<float>::quiet_NaN() : 3.5f;
        dirty->samples[i * 2 + 1] = (i % 4 == 1) ? -std::numeric_limits<float>::infinity() : -2.5f;
    }
    REQUIRE(engine.set_clip(dirty, true));
    REQUIRE(engine.play());
    wait_until([&] { return !engine.playing(); });
    CHECK(engine.sanitized_non_finite_total() > 0);
    CHECK(engine.clamped_samples_total() > 0);

    // Shutdown is idempotent.
    engine.shutdown();
    engine.shutdown();
    CHECK_FALSE(engine.device_initialized());
    CHECK_FALSE(engine.playing());
}

TEST_CASE("rapid clip replacement and zero-copy backing remain data-race-free under concurrent polling") {
    EnvGuard audio_env(caliper_env::kAudio);
    EnvGuard backend_env(caliper_env::kAudioBackend);
    audio_env.set("1");
    backend_env.set("null");

    AudioEngine engine;
    auto initial = make_tone_clip(16000, 1, 16000);
    REQUIRE(engine.set_clip(initial));
    REQUIRE(engine.play());

    std::atomic<bool> stop_reader{false};
    std::atomic<std::uint64_t> polls{0};
    std::thread reader([&] {
        while (!stop_reader.load(std::memory_order_relaxed)) {
            const auto [pos, dur] = engine.position_and_duration();
            (void)engine.playing();
            CHECK(std::isfinite(pos));
            CHECK(pos >= 0.0);
            CHECK(pos <= dur + 1e-6);
            polls.fetch_add(1, std::memory_order_relaxed);
        }
    });

    // Rapidly swap owned and zero-copy external-backed clips across mono/stereo and sample rates.
    for (int i = 0; i < 200; ++i) {
        if (i % 3 == 0) {
            auto buf = std::make_shared<std::vector<float>>(3200, 0.2f);
            auto clip = std::make_shared<AudioClipData>();
            clip->sample_rate = 16000;
            clip->channels = (i % 2 == 0) ? 1u : 2u;
            clip->frames = 3200 / clip->channels;
            clip->storage_owner = buf;
            clip->external_samples = buf->data();
            CHECK(engine.set_clip(clip, false));
        } else {
            const std::uint32_t sr = (i == 100) ? 48000u : 16000u;
            const std::uint32_t ch = (i % 2 == 0) ? 1u : 2u;
            CHECK(engine.set_clip(make_tone_clip(sr, ch, sr / 4), false));
        }
        if (i % 25 == 0) {
            engine.seek(0.05);
        }
    }

    stop_reader.store(true, std::memory_order_relaxed);
    reader.join();
    CHECK(polls.load() > 0);

    // Wait for quiescent audio callback and verify all deferred clips reclaim cleanly. A short
    // clip can reach its end during the swaps, and a change of the sample rate then leaves the
    // device stopped. play() starts the device again, or it fails.
    REQUIRE(engine.play());
    wait_callbacks(engine, 2);
    CHECK(engine.retired_queue_size() == 0);

    engine.clear_clip();
    CHECK_FALSE(engine.playing());
    CHECK(engine.duration() == 0.0);
    engine.shutdown();
    CHECK_FALSE(engine.device_initialized());
}

}  // TEST_SUITE("audio_engine")
