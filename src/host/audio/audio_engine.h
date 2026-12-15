#pragma once

#include "audio/audio_gate.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace caliper_audio {

inline constexpr std::uint32_t kMinSampleRateHz = 8000u;
inline constexpr std::uint32_t kMaxSampleRateHz = 192000u;
inline constexpr std::uint32_t kDeviceChannels = 2u;

inline std::int64_t steady_now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline float sanitize_sample(float x,
                             std::uint64_t* non_finite_count = nullptr,
                             std::uint64_t* clamped_count = nullptr) noexcept {
    if (!std::isfinite(x)) {
        if (non_finite_count != nullptr) {
            ++(*non_finite_count);
        }
        return 0.0f;
    }
    if (x > 1.0f) {
        if (clamped_count != nullptr) {
            ++(*clamped_count);
        }
        return 1.0f;
    }
    if (x < -1.0f) {
        if (clamped_count != nullptr) {
            ++(*clamped_count);
        }
        return -1.0f;
    }
    return x;
}

struct AudioClipData {
    // Interleaved frames-first [frames, channels] float32 PCM.
    // Either owned in `samples` or zero-copy backed by `storage_owner` + `external_samples`.
    std::vector<float> samples;
    std::shared_ptr<const void> storage_owner;
    const float* external_samples = nullptr;
    std::uint64_t frames = 0;
    std::uint32_t channels = 1;       // 1 (mono) or 2 (stereo)
    std::uint32_t sample_rate = 16000;
    std::uint64_t clip_id = 0;

    const float* data() const noexcept {
        return external_samples != nullptr ? external_samples : samples.data();
    }

    std::size_t sample_count() const noexcept {
        if (external_samples != nullptr) {
            if (channels == 0 || frames > (std::numeric_limits<std::size_t>::max() / channels)) {
                return 0;
            }
            return static_cast<std::size_t>(frames) * static_cast<std::size_t>(channels);
        }
        return samples.size();
    }

    bool valid() const noexcept {
        if (frames == 0 || (channels != 1u && channels != 2u) ||
            sample_rate < kMinSampleRateHz || sample_rate > kMaxSampleRateHz) {
            return false;
        }
        if (frames > (std::numeric_limits<std::size_t>::max() / channels)) {
            return false;
        }
        const std::size_t needed = static_cast<std::size_t>(frames) * static_cast<std::size_t>(channels);
        return data() != nullptr && sample_count() >= needed;
    }

    double duration_s() const noexcept {
        if (sample_rate == 0 || frames == 0) {
            return 0.0;
        }
        return static_cast<double>(frames) / static_cast<double>(sample_rate);
    }
};

struct ClockSnapshot {
    std::uint64_t version = 0;
    std::uint64_t consumed_frames = 0;
    std::int64_t callback_t_ns = 0;
    std::uint64_t latency_frames = 0;
    std::uint32_t clip_sample_rate = 0;
    std::uint64_t clip_total_frames = 0;
    std::uint32_t dev_period_frames = 0;
    std::uint32_t dev_sample_rate = 0;
    std::uint32_t seek_generation = 0;
    std::uint64_t clip_id = 0;
    bool playing = false;
    bool eof = false;
};

// Bounded sub-period monotonic playhead formula (Audacity AudioIO::GetStreamTime style).
inline double compute_bounded_clock_raw(const ClockSnapshot& snap, std::int64_t now_ns) noexcept {
    if (snap.clip_sample_rate == 0 || snap.clip_total_frames == 0) {
        return 0.0;
    }
    const double fs = static_cast<double>(snap.clip_sample_rate);
    const double duration_s = static_cast<double>(snap.clip_total_frames) / fs;

    double period_s = 0.010;
    if (snap.dev_sample_rate > 0 && snap.dev_period_frames > 0) {
        period_s = static_cast<double>(snap.dev_period_frames) /
                   static_cast<double>(snap.dev_sample_rate);
    }

    const double raw_dt = static_cast<double>(now_ns - snap.callback_t_ns) * 1e-9;
    const double delta_t = std::clamp(raw_dt, 0.0, 2.0 * period_s);

    const double audible_frames =
        (snap.consumed_frames > snap.latency_frames)
            ? static_cast<double>(snap.consumed_frames - snap.latency_frames)
            : 0.0;

    return std::clamp((audible_frames / fs) + delta_t, 0.0, duration_s);
}

struct RenderStats {
    std::uint64_t frames_consumed = 0;
    std::uint64_t non_finite_sanitized = 0;
    std::uint64_t clamped_samples = 0;
    bool hit_eof = false;
};

// Pure PCM render step shared by the real-time audio callback and deterministic unit tests.
inline RenderStats render_pcm_stereo(const AudioClipData* clip,
                                     std::uint64_t start_frame,
                                     float* out_stereo,
                                     std::uint32_t frame_count) noexcept {
    RenderStats stats{};
    if (out_stereo == nullptr || frame_count == 0) {
        return stats;
    }

    if (clip == nullptr || !clip->valid()) {
        std::memset(out_stereo, 0,
                    static_cast<std::size_t>(frame_count) * kDeviceChannels * sizeof(float));
        stats.hit_eof = true;
        return stats;
    }

    const std::uint64_t cursor = std::min(start_frame, clip->frames);
    const std::uint64_t remaining = clip->frames - cursor;
    const std::uint32_t to_copy = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(remaining, static_cast<std::uint64_t>(frame_count)));

    const float* src = clip->data();
    if (clip->channels == 1u) {
        for (std::uint32_t i = 0; i < to_copy; ++i) {
            const float s = sanitize_sample(src[cursor + i],
                                            &stats.non_finite_sanitized,
                                            &stats.clamped_samples);
            out_stereo[2u * i] = s;
            out_stereo[2u * i + 1u] = s;
        }
    } else {
        for (std::uint32_t i = 0; i < to_copy; ++i) {
            const std::size_t base = static_cast<std::size_t>(cursor + i) * 2u;
            out_stereo[2u * i] = sanitize_sample(src[base],
                                                 &stats.non_finite_sanitized,
                                                 &stats.clamped_samples);
            out_stereo[2u * i + 1u] = sanitize_sample(src[base + 1u],
                                                      &stats.non_finite_sanitized,
                                                      &stats.clamped_samples);
        }
    }

    if (to_copy < frame_count) {
        std::memset(out_stereo + static_cast<std::size_t>(to_copy) * kDeviceChannels,
                    0,
                    static_cast<std::size_t>(frame_count - to_copy) * kDeviceChannels * sizeof(float));
    }

    stats.frames_consumed = to_copy;
    stats.hit_eof = (cursor + to_copy >= clip->frames);
    return stats;
}

#if defined(__EMSCRIPTEN__)

// Zero-dependency Emscripten no-op stub so BlueprintRuntime compiles cleanly under Wasm.
class AudioEngine {
public:
    AudioEngine() = default;
    ~AudioEngine() = default;
    AudioEngine(const AudioEngine&) = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    bool set_clip(std::shared_ptr<const AudioClipData>, bool = true) { return false; }
    void clear_clip() {}
    bool play() { return false; }
    void pause() {}
    bool seek(double) { return false; }
    double position() const { return 0.0; }
    double duration() const { return 0.0; }
    std::pair<double, double> position_and_duration() const { return {0.0, 0.0}; }
    bool playing() const noexcept { return false; }
    bool device_initialized() const { return false; }
    std::uint32_t device_sample_rate() const { return 0; }
    std::uint64_t callback_count() const noexcept { return 0; }
    std::uint64_t device_reopen_count() const { return 0; }
    std::uint64_t sanitized_non_finite_total() const noexcept { return 0; }
    std::uint64_t clamped_samples_total() const noexcept { return 0; }
    std::size_t retired_queue_size() const { return 0; }
    void shutdown() {}
};

#else

class AudioEngine {
public:
    AudioEngine();
    ~AudioEngine();
    AudioEngine(const AudioEngine&) = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    // Publishes an immutable clip into the lock-free double buffer.
    // Opens zero devices; reopens an already-open device only when sample_rate changes.
    bool set_clip(std::shared_ptr<const AudioClipData> clip, bool reset_playhead = true);
    void clear_clip();

    // Lazily initializes miniaudio on the first enabled play().
    bool play();
    void pause();
    bool seek(double seconds);

    // Bounded sub-period monotonic playhead query in [0, duration].
    double position() const;
    double duration() const;
    std::pair<double, double> position_and_duration() const;

    // Lock-free atomic playback state query.
    bool playing() const noexcept;

    bool device_initialized() const;
    std::uint32_t device_sample_rate() const;
    std::uint64_t callback_count() const noexcept;
    std::uint64_t device_reopen_count() const;
    std::uint64_t sanitized_non_finite_total() const noexcept;
    std::uint64_t clamped_samples_total() const noexcept;
    std::size_t retired_queue_size() const;

    // Stops and closes the miniaudio device and context cleanly. Idempotent.
    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif

}  // namespace caliper_audio
