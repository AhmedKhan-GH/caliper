// Desktop single-TU miniaudio playback engine with lock-free double-buffered
// clip publication, real-time sample sanitization, and monotonic clock.

#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif

#if defined(__APPLE__) && !defined(MA_NO_RUNTIME_LINKING)
#define MA_NO_RUNTIME_LINKING
#endif

#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_DECODING
#define MA_NO_ENCODING
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_GENERATION
#include "miniaudio.h"

#include "audio/audio_engine.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace caliper_audio {
namespace {

static_assert(std::atomic<const void*>::is_always_lock_free,
              "Pointer atomics must be lock-free for real-time audio callback");
static_assert(std::atomic<std::uint64_t>::is_always_lock_free,
              "64-bit atomics must be lock-free for real-time audio callback");
static_assert(std::atomic<std::uint32_t>::is_always_lock_free,
              "32-bit atomics must be lock-free for real-time audio callback");

// Wait-free single-writer (audio thread), lock-free reader (display thread)
// atomic-field seqlock, C++17 data-race-free under ThreadSanitizer.
class AtomicClockBuffer {
public:
    void publish(const ClockSnapshot& snap) noexcept {
        const std::uint64_t s = seq_.load(std::memory_order_relaxed);
        seq_.store(s + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);

        consumed_frames_.store(snap.consumed_frames, std::memory_order_relaxed);
        callback_t_ns_.store(snap.callback_t_ns, std::memory_order_relaxed);
        latency_frames_.store(snap.latency_frames, std::memory_order_relaxed);
        clip_sample_rate_.store(snap.clip_sample_rate, std::memory_order_relaxed);
        clip_total_frames_.store(snap.clip_total_frames, std::memory_order_relaxed);
        dev_period_frames_.store(snap.dev_period_frames, std::memory_order_relaxed);
        dev_sample_rate_.store(snap.dev_sample_rate, std::memory_order_relaxed);
        seek_generation_.store(snap.seek_generation, std::memory_order_relaxed);
        clip_id_.store(snap.clip_id, std::memory_order_relaxed);
        playing_.store(snap.playing, std::memory_order_relaxed);
        eof_.store(snap.eof, std::memory_order_relaxed);

        seq_.store(s + 2u, std::memory_order_release);
    }

    ClockSnapshot read() const noexcept {
        ClockSnapshot out{};
        for (;;) {
            const std::uint64_t s1 = seq_.load(std::memory_order_acquire);
            if ((s1 & 1u) != 0u) {
                continue;
            }
            out.consumed_frames = consumed_frames_.load(std::memory_order_relaxed);
            out.callback_t_ns = callback_t_ns_.load(std::memory_order_relaxed);
            out.latency_frames = latency_frames_.load(std::memory_order_relaxed);
            out.clip_sample_rate = clip_sample_rate_.load(std::memory_order_relaxed);
            out.clip_total_frames = clip_total_frames_.load(std::memory_order_relaxed);
            out.dev_period_frames = dev_period_frames_.load(std::memory_order_relaxed);
            out.dev_sample_rate = dev_sample_rate_.load(std::memory_order_relaxed);
            out.seek_generation = seek_generation_.load(std::memory_order_relaxed);
            out.clip_id = clip_id_.load(std::memory_order_relaxed);
            out.playing = playing_.load(std::memory_order_relaxed);
            out.eof = eof_.load(std::memory_order_relaxed);

            std::atomic_thread_fence(std::memory_order_acquire);
            const std::uint64_t s2 = seq_.load(std::memory_order_relaxed);
            if (s1 == s2) {
                out.version = s1;
                return out;
            }
        }
    }

    void reset() noexcept {
        ClockSnapshot zero{};
        publish(zero);
    }

private:
    std::atomic<std::uint64_t> seq_{0};
    std::atomic<std::uint64_t> consumed_frames_{0};
    std::atomic<std::int64_t> callback_t_ns_{0};
    std::atomic<std::uint64_t> latency_frames_{0};
    std::atomic<std::uint32_t> clip_sample_rate_{0};
    std::atomic<std::uint64_t> clip_total_frames_{0};
    std::atomic<std::uint32_t> dev_period_frames_{0};
    std::atomic<std::uint32_t> dev_sample_rate_{0};
    std::atomic<std::uint32_t> seek_generation_{0};
    std::atomic<std::uint64_t> clip_id_{0};
    std::atomic<bool> playing_{false};
    std::atomic<bool> eof_{false};
};

struct PublishedClip {
    std::shared_ptr<const AudioClipData> clip;
    std::uint64_t id = 0;
};

}  // namespace

struct AudioEngine::Impl {
    static constexpr std::uint64_t kSeekFrameBits = 40u;
    static constexpr std::uint64_t kSeekFrameMask = (std::uint64_t{1} << kSeekFrameBits) - 1u;
    static constexpr std::uint32_t kSeekGenMask = 0x00FFFFFFu;

    struct RetiredClip {
        std::shared_ptr<const PublishedClip> entry;
        std::uint64_t safe_epoch = 0;
    };

    static std::uint64_t pack_seek(std::uint32_t gen, std::uint64_t frame) noexcept {
        return (static_cast<std::uint64_t>(gen & kSeekGenMask) << kSeekFrameBits) |
               (frame & kSeekFrameMask);
    }

    static std::uint32_t unpack_seek_gen(std::uint64_t word) noexcept {
        return static_cast<std::uint32_t>((word >> kSeekFrameBits) & kSeekGenMask);
    }

    static std::uint64_t unpack_seek_frame(std::uint64_t word) noexcept {
        return word & kSeekFrameMask;
    }

    static std::uint64_t seconds_to_frame(double seconds,
                                          std::uint32_t sample_rate,
                                          std::uint64_t total_frames) noexcept {
        if (seconds <= 0.0 || sample_rate == 0 || total_frames == 0) {
            return 0;
        }
        const long long raw = std::llround(seconds * static_cast<double>(sample_rate));
        if (raw <= 0) {
            return 0;
        }
        const std::uint64_t frame = static_cast<std::uint64_t>(raw);
        return std::min(frame, total_frames);
    }

    bool playing_lockfree() const noexcept {
        return (transport_state_.load(std::memory_order_acquire) & std::uint64_t{1}) != 0u;
    }

    void bump_seek_locked(std::uint64_t frame) noexcept {
        expected_seek_gen_ = (expected_seek_gen_ + 1u) & kSeekGenMask;
        if (expected_seek_gen_ == 0u) {
            expected_seek_gen_ = 1u;
        }
        seek_word_.store(pack_seek(expected_seek_gen_, frame), std::memory_order_release);
    }

    void set_transport_locked(bool want_playing) noexcept {
        const std::uint64_t cur = transport_state_.load(std::memory_order_relaxed);
        const std::uint64_t next_gen = ((cur >> 1) + 1u) << 1;
        const std::uint64_t next_val = next_gen | (want_playing ? std::uint64_t{1} : std::uint64_t{0});
        transport_state_.store(next_val, std::memory_order_release);
    }

    void reclaim_retired_locked() const {
        if (retired_.empty()) {
            return;
        }
        const std::uint64_t cur_epoch = cb_epoch_.load(std::memory_order_acquire);
        auto it = std::remove_if(
            retired_.begin(), retired_.end(),
            [cur_epoch](const RetiredClip& entry) { return cur_epoch >= entry.safe_epoch; });
        retired_.erase(it, retired_.end());
    }

    void retire_if_needed_locked(std::shared_ptr<const PublishedClip> entry,
                                 std::uint64_t epoch_after_publish) {
        if (!entry) {
            return;
        }
        if ((epoch_after_publish & std::uint64_t{1}) != 0u) {
            retired_.push_back(RetiredClip{std::move(entry), epoch_after_publish + 1u});
        } else {
            entry.reset();
        }
    }

    double position_locked(std::int64_t now_ns) const {
        if (!current_entry_ || !current_entry_->clip || !current_entry_->clip->valid()) {
            return 0.0;
        }
        const double duration_s = current_entry_->clip->duration_s();
        const bool is_playing = playing_lockfree();
        const ClockSnapshot snap = clock_.read();

        if (snap.version == 0 ||
            snap.seek_generation != expected_seek_gen_ ||
            snap.clip_id != current_entry_->id) {
            return std::clamp(t_prev_, 0.0, duration_s);
        }

        if (snap.eof) {
            t_prev_ = duration_s;
            paused_position_s_ = duration_s;
            return duration_s;
        }

        if (!is_playing) {
            return std::clamp(paused_position_s_, 0.0, duration_s);
        }

        const double t_raw = compute_bounded_clock_raw(snap, now_ns);
        const double t_pos = std::clamp(std::max(t_prev_, t_raw), 0.0, duration_s);
        t_prev_ = t_pos;
        return t_pos;
    }

    bool init_context_locked() {
        if (context_initialized_) {
            return true;
        }
        ma_context_config ctx_cfg = ma_context_config_init();
        const char* override_env = caliper_audio::backend_override();
        const bool want_null = (override_env != nullptr && std::strcmp(override_env, "null") == 0);
        ma_result res = MA_ERROR;
        if (want_null) {
            const ma_backend backends[] = {ma_backend_null};
            res = ma_context_init(backends, 1, &ctx_cfg, &context_);
        } else {
            res = ma_context_init(nullptr, 0, &ctx_cfg, &context_);
        }
        if (res != MA_SUCCESS) {
            return false;
        }
        context_initialized_ = true;
        return true;
    }

    bool init_device_locked(std::uint32_t sample_rate) {
        if (!init_context_locked()) {
            return false;
        }
        ma_device_config dev_cfg = ma_device_config_init(ma_device_type_playback);
        dev_cfg.playback.format = ma_format_f32;
        dev_cfg.playback.channels = kDeviceChannels;
        dev_cfg.sampleRate = sample_rate;
        dev_cfg.periodSizeInMilliseconds = 10;
        dev_cfg.dataCallback = &Impl::data_callback;
        dev_cfg.pUserData = this;

        const ma_result res = ma_device_init(&context_, &dev_cfg, &device_);
        if (res != MA_SUCCESS) {
            return false;
        }
        device_initialized_ = true;
        device_sample_rate_ = sample_rate;
        return true;
    }

    bool ensure_device_started_locked(std::uint32_t sample_rate) {
        if (device_initialized_ && device_sample_rate_ != sample_rate) {
            return reconfigure_device_locked(sample_rate, true);
        }
        if (!device_initialized_) {
            if (!init_device_locked(sample_rate)) {
                return false;
            }
            if (ma_device_start(&device_) != MA_SUCCESS) {
                ma_device_uninit(&device_);
                device_initialized_ = false;
                device_sample_rate_ = 0;
                return false;
            }
            return true;
        }
        if (ma_device_get_state(&device_) != ma_device_state_started) {
            return ma_device_start(&device_) == MA_SUCCESS;
        }
        return true;
    }

    bool reconfigure_device_locked(std::uint32_t new_sample_rate, bool start_after) {
        if (device_initialized_) {
            ma_device_uninit(&device_);
            device_initialized_ = false;
            device_sample_rate_ = 0;
            ++device_reopen_count_;
        }
        reclaim_retired_locked();

        // Audio callback thread is joined here: safe to reset callback-private state.
        cb_cursor_ = 0;
        cb_last_seek_gen_ = 0;
        cb_last_clip_id_ = 0;

        if (!init_device_locked(new_sample_rate)) {
            return false;
        }
        if (start_after) {
            if (ma_device_start(&device_) != MA_SUCCESS) {
                ma_device_uninit(&device_);
                device_initialized_ = false;
                device_sample_rate_ = 0;
                return false;
            }
        }
        return true;
    }

    // Real-time audio callback: zero heap allocations, zero locks, zero syscalls.
    static void data_callback(ma_device* device,
                              void* output,
                              const void* /*input*/,
                              ma_uint32 frame_count) {
        auto* self = static_cast<Impl*>(device->pUserData);
        self->on_audio_callback(device, static_cast<float*>(output), frame_count);
    }

    void on_audio_callback(ma_device* device, float* out, ma_uint32 frame_count) noexcept {
        // Enter quiescent-epoch critical section (odd epoch).
        cb_epoch_.fetch_add(1u, std::memory_order_seq_cst);
        callback_count_.fetch_add(1u, std::memory_order_relaxed);

        const std::uint32_t slot_idx = active_slot_.load(std::memory_order_seq_cst);
        const PublishedClip* entry = slot_ptrs_[slot_idx].load(std::memory_order_acquire);
        const std::uint64_t st = transport_state_.load(std::memory_order_acquire);
        const bool is_playing = (st & std::uint64_t{1}) != 0u;

        const std::uint64_t sw = seek_word_.load(std::memory_order_acquire);
        const std::uint32_t sw_gen = unpack_seek_gen(sw);
        const std::uint64_t sw_frame = unpack_seek_frame(sw);

        if (sw_gen != cb_last_seek_gen_) {
            cb_last_seek_gen_ = sw_gen;
            cb_cursor_ = sw_frame;
        }

        const AudioClipData* clip = (entry != nullptr) ? entry->clip.get() : nullptr;
        if (clip == nullptr || !is_playing) {
            std::memset(out, 0,
                        static_cast<std::size_t>(frame_count) * kDeviceChannels * sizeof(float));
            cb_epoch_.fetch_add(1u, std::memory_order_seq_cst);
            return;
        }

        if (entry->id != cb_last_clip_id_) {
            cb_last_clip_id_ = entry->id;
            if (cb_cursor_ > clip->frames) {
                cb_cursor_ = clip->frames;
            }
        }

        const RenderStats rstats = render_pcm_stereo(clip, cb_cursor_, out, frame_count);
        cb_cursor_ += rstats.frames_consumed;

        if (rstats.non_finite_sanitized > 0) {
            sanitized_non_finite_total_.fetch_add(rstats.non_finite_sanitized,
                                                  std::memory_order_relaxed);
        }
        if (rstats.clamped_samples > 0) {
            clamped_samples_total_.fetch_add(rstats.clamped_samples,
                                             std::memory_order_relaxed);
        }

        bool still_playing = true;
        if (rstats.hit_eof) {
            // Clear playing bit only if control thread has not issued a newer generation.
            std::uint64_t expected = st;
            transport_state_.compare_exchange_strong(
                expected, st & ~std::uint64_t{1},
                std::memory_order_acq_rel, std::memory_order_acquire);
            still_playing = false;
        }

        const std::uint32_t dev_sr = device->playback.internalSampleRate > 0
                                         ? device->playback.internalSampleRate
                                         : device->sampleRate;
        const std::uint32_t dev_period = device->playback.internalPeriodSizeInFrames > 0
                                             ? device->playback.internalPeriodSizeInFrames
                                             : frame_count;

        std::uint64_t latency_frames = frame_count;
        if (dev_sr > 0 && dev_period > 0 && clip->sample_rate > 0) {
            const double scaled =
                static_cast<double>(dev_period) *
                (static_cast<double>(clip->sample_rate) / static_cast<double>(dev_sr));
            latency_frames = static_cast<std::uint64_t>(std::llround(scaled));
        }

        ClockSnapshot snap{};
        snap.consumed_frames = cb_cursor_;
        snap.callback_t_ns = steady_now_ns();
        snap.latency_frames = latency_frames;
        snap.clip_sample_rate = clip->sample_rate;
        snap.clip_total_frames = clip->frames;
        snap.dev_period_frames = dev_period;
        snap.dev_sample_rate = dev_sr;
        snap.seek_generation = sw_gen;
        snap.clip_id = entry->id;
        snap.playing = still_playing;
        snap.eof = rstats.hit_eof;
        clock_.publish(snap);

        // Exit quiescent-epoch critical section (even epoch).
        cb_epoch_.fetch_add(1u, std::memory_order_seq_cst);
    }

    void shutdown_locked() {
        set_transport_locked(false);

        if (device_initialized_) {
            ma_device_uninit(&device_);
            device_initialized_ = false;
            device_sample_rate_ = 0;
        }
        if (context_initialized_) {
            ma_context_uninit(&context_);
            context_initialized_ = false;
        }

        // Audio callback thread is fully joined; reclaim everything safely.
        slot_ptrs_[0].store(nullptr, std::memory_order_relaxed);
        slot_ptrs_[1].store(nullptr, std::memory_order_relaxed);
        slots_[0].reset();
        slots_[1].reset();
        current_entry_.reset();
        retired_.clear();
        clock_.reset();
        cb_cursor_ = 0;
        cb_last_seek_gen_ = 0;
        cb_last_clip_id_ = 0;
        t_prev_ = 0.0;
        paused_position_s_ = 0.0;
    }

    // Display/control thread state (never touched by data_callback).
    mutable std::mutex display_mutex_;
    bool context_initialized_ = false;
    bool device_initialized_ = false;
    std::uint32_t device_sample_rate_ = 0;
    std::uint64_t device_reopen_count_ = 0;
    ma_context context_{};
    ma_device device_{};

    std::uint64_t next_clip_id_ = 1;
    std::shared_ptr<const PublishedClip> slots_[2];
    std::shared_ptr<const PublishedClip> current_entry_;
    mutable std::vector<RetiredClip> retired_;
    std::uint32_t expected_seek_gen_ = 0;
    mutable double t_prev_ = 0.0;
    mutable double paused_position_s_ = 0.0;

    // Lock-free shared atomics between control thread and real-time audio callback.
    std::atomic<const PublishedClip*> slot_ptrs_[2]{{nullptr}, {nullptr}};
    std::atomic<std::uint32_t> active_slot_{0};
    std::atomic<std::uint64_t> cb_epoch_{0};
    std::atomic<std::uint64_t> transport_state_{0};
    std::atomic<std::uint64_t> seek_word_{0};
    AtomicClockBuffer clock_;

    // Audio-thread-private state (only mutated by audio callback or when device is uninitialized).
    std::uint64_t cb_cursor_ = 0;
    std::uint32_t cb_last_seek_gen_ = 0;
    std::uint64_t cb_last_clip_id_ = 0;

    // Diagnostic counters.
    std::atomic<std::uint64_t> callback_count_{0};
    std::atomic<std::uint64_t> sanitized_non_finite_total_{0};
    std::atomic<std::uint64_t> clamped_samples_total_{0};
};

AudioEngine::AudioEngine() : impl_(std::make_unique<Impl>()) {}

AudioEngine::~AudioEngine() {
    shutdown();
}

bool AudioEngine::set_clip(std::shared_ptr<const AudioClipData> clip, bool reset_playhead) {
    if (!caliper_audio::enabled()) {
        return false;
    }
    if (!clip || !clip->valid()) {
        return false;
    }

    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    impl_->reclaim_retired_locked();

    const bool was_playing = impl_->playing_lockfree();
    const double prev_pos = reset_playhead ? 0.0 : impl_->position_locked(steady_now_ns());

    const std::uint64_t id = impl_->next_clip_id_++;
    auto published = std::make_shared<PublishedClip>(PublishedClip{std::move(clip), id});

    const std::uint32_t next_slot = 1u - impl_->active_slot_.load(std::memory_order_relaxed);
    std::shared_ptr<const PublishedClip> evicted = std::move(impl_->slots_[next_slot]);
    impl_->slots_[next_slot] = published;
    impl_->slot_ptrs_[next_slot].store(published.get(), std::memory_order_seq_cst);
    impl_->active_slot_.store(next_slot, std::memory_order_seq_cst);

    const std::uint64_t epoch_after_publish = impl_->cb_epoch_.load(std::memory_order_seq_cst);
    impl_->retire_if_needed_locked(std::move(evicted), epoch_after_publish);

    impl_->current_entry_ = published;
    const double dur = published->clip->duration_s();
    const double new_pos = std::clamp(prev_pos, 0.0, dur);
    const std::uint64_t new_frame =
        Impl::seconds_to_frame(new_pos, published->clip->sample_rate, published->clip->frames);

    impl_->t_prev_ = new_pos;
    impl_->paused_position_s_ = new_pos;
    impl_->bump_seek_locked(new_frame);
    impl_->set_transport_locked(was_playing);

    if (impl_->device_initialized_ && published->clip->sample_rate != impl_->device_sample_rate_) {
        if (!impl_->reconfigure_device_locked(published->clip->sample_rate, was_playing)) {
            impl_->set_transport_locked(false);
            return false;
        }
    }

    impl_->reclaim_retired_locked();
    return true;
}

void AudioEngine::clear_clip() {
    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    impl_->reclaim_retired_locked();
    impl_->set_transport_locked(false);

    const std::uint32_t cur_slot = impl_->active_slot_.load(std::memory_order_relaxed);
    const std::uint32_t next_slot = 1u - cur_slot;
    std::shared_ptr<const PublishedClip> evicted_next = std::move(impl_->slots_[next_slot]);
    impl_->slot_ptrs_[next_slot].store(nullptr, std::memory_order_seq_cst);
    impl_->active_slot_.store(next_slot, std::memory_order_seq_cst);

    std::shared_ptr<const PublishedClip> evicted_cur = std::move(impl_->slots_[cur_slot]);
    impl_->slot_ptrs_[cur_slot].store(nullptr, std::memory_order_seq_cst);

    const std::uint64_t epoch_after_publish = impl_->cb_epoch_.load(std::memory_order_seq_cst);
    impl_->retire_if_needed_locked(std::move(evicted_next), epoch_after_publish);
    impl_->retire_if_needed_locked(std::move(evicted_cur), epoch_after_publish);

    impl_->current_entry_.reset();
    impl_->t_prev_ = 0.0;
    impl_->paused_position_s_ = 0.0;
    impl_->bump_seek_locked(0);
    impl_->reclaim_retired_locked();
}

bool AudioEngine::play() {
    if (!caliper_audio::enabled()) {
        return false;
    }

    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    impl_->reclaim_retired_locked();
    if (!impl_->current_entry_ || !impl_->current_entry_->clip) {
        return false;
    }

    const AudioClipData& clip = *impl_->current_entry_->clip;
    const double dur = clip.duration_s();
    double start_pos = impl_->position_locked(steady_now_ns());
    if (start_pos >= dur) {
        start_pos = 0.0;
    }
    const std::uint64_t start_frame =
        Impl::seconds_to_frame(start_pos, clip.sample_rate, clip.frames);

    impl_->t_prev_ = start_pos;
    impl_->paused_position_s_ = start_pos;
    impl_->bump_seek_locked(start_frame);
    impl_->set_transport_locked(true);

    if (!impl_->ensure_device_started_locked(clip.sample_rate)) {
        impl_->set_transport_locked(false);
        return false;
    }
    return true;
}

void AudioEngine::pause() {
    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    impl_->reclaim_retired_locked();
    if (!impl_->current_entry_ || !impl_->current_entry_->clip) {
        impl_->set_transport_locked(false);
        return;
    }

    const AudioClipData& clip = *impl_->current_entry_->clip;
    const double cur = impl_->position_locked(steady_now_ns());
    const std::uint64_t cur_frame = Impl::seconds_to_frame(cur, clip.sample_rate, clip.frames);
    impl_->paused_position_s_ = cur;
    impl_->t_prev_ = cur;
    impl_->bump_seek_locked(cur_frame);
    impl_->set_transport_locked(false);
}

bool AudioEngine::seek(double seconds) {
    if (!caliper_audio::enabled() || !std::isfinite(seconds)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    impl_->reclaim_retired_locked();
    if (!impl_->current_entry_ || !impl_->current_entry_->clip) {
        return false;
    }

    const AudioClipData& clip = *impl_->current_entry_->clip;
    const bool was_playing = impl_->playing_lockfree();
    const double clamped_s = std::clamp(seconds, 0.0, clip.duration_s());
    const std::uint64_t target_frame =
        Impl::seconds_to_frame(clamped_s, clip.sample_rate, clip.frames);

    impl_->t_prev_ = clamped_s;
    impl_->paused_position_s_ = clamped_s;
    impl_->bump_seek_locked(target_frame);
    impl_->set_transport_locked(was_playing);
    return true;
}

double AudioEngine::position() const {
    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    impl_->reclaim_retired_locked();
    return impl_->position_locked(steady_now_ns());
}

double AudioEngine::duration() const {
    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    return (impl_->current_entry_ && impl_->current_entry_->clip)
               ? impl_->current_entry_->clip->duration_s()
               : 0.0;
}

std::pair<double, double> AudioEngine::position_and_duration() const {
    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    impl_->reclaim_retired_locked();
    const double dur = (impl_->current_entry_ && impl_->current_entry_->clip)
                           ? impl_->current_entry_->clip->duration_s()
                           : 0.0;
    return {impl_->position_locked(steady_now_ns()), dur};
}

bool AudioEngine::playing() const noexcept {
    return impl_->playing_lockfree();
}

bool AudioEngine::device_initialized() const {
    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    return impl_->device_initialized_;
}

std::uint32_t AudioEngine::device_sample_rate() const {
    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    return impl_->device_sample_rate_;
}

std::uint64_t AudioEngine::callback_count() const noexcept {
    return impl_->callback_count_.load(std::memory_order_acquire);
}

std::uint64_t AudioEngine::device_reopen_count() const {
    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    return impl_->device_reopen_count_;
}

std::uint64_t AudioEngine::sanitized_non_finite_total() const noexcept {
    return impl_->sanitized_non_finite_total_.load(std::memory_order_acquire);
}

std::uint64_t AudioEngine::clamped_samples_total() const noexcept {
    return impl_->clamped_samples_total_.load(std::memory_order_acquire);
}

std::size_t AudioEngine::retired_queue_size() const {
    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    impl_->reclaim_retired_locked();
    return impl_->retired_.size();
}

void AudioEngine::shutdown() {
    std::lock_guard<std::mutex> lock(impl_->display_mutex_);
    impl_->shutdown_locked();
}

}  // namespace caliper_audio
