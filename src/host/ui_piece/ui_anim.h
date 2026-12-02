#pragma once

#include "ui_piece/ui_limits.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

struct lua_State;

namespace caliper_ui {

enum class AnimCurve {
    Smooth,
    OutCubic,
    Linear,
};

struct AnimOptions {
    static constexpr double kDefaultDuration = 0.22;
    static constexpr double kDefaultEpsilon = 1e-4;

    double duration = kDefaultDuration;
    AnimCurve curve = AnimCurve::OutCubic;
    std::optional<double> from;
    double epsilon = kDefaultEpsilon;
};

// Evaluates the easing curve at progress t in [0, 1], matching
// src/builder/programs/library/lib/easing/1.wgsl:
//   easing__smooth(t)    = x * x * (3.0 - 2.0 * x)
//   easing__out_cubic(t) = 1.0 - (1.0 - x)^3
//   linear(t)            = x
double eval_anim_curve(AnimCurve curve, double t);
double eval_easing_smooth(double t);
double eval_easing_out_cubic(double t);
double eval_easing_linear(double t);

// Deterministic host-owned animation channel table scoped to one UiVm instance.
// Bounds live channels at max_channels with O(1) LRU eviction and O(1) settle
// queries across the current and previous frames.
class UiAnimTable {
public:
    explicit UiAnimTable(std::size_t max_channels = limits::kAnimChannelsMax);

    UiAnimTable(const UiAnimTable&) = delete;
    UiAnimTable& operator=(const UiAnimTable&) = delete;

    void set_max_channels(std::size_t max_channels);
    std::size_t max_channels() const { return max_channels_; }
    std::size_t size() const { return index_.size(); }

    void clear();

    // Advances the monotonic frame counter and stores a sanitized dt for this frame.
    void begin_frame(double dt);

    // Evaluates and advances channel `id` toward `target` once per frame.
    // On first call, initializes to `opts.from` if finite, else `target` (or 0).
    // When `target` changes beyond `opts.epsilon`, retargets smoothly from the
    // current interpolated value over `opts.duration`.
    double value(std::string_view id, double target, const AnimOptions& opts = {});

    // Convenience pair over synchronized channels `id .. ":x"` and `id .. ":y"`.
    std::pair<double, double> vec2(
        std::string_view id,
        double tx,
        double ty,
        const AnimOptions& opts = {});

    // True when `id` (or its `:x`/`:y` vec2 pair) has reached its target.
    // Unknown or evicted channels report true.
    bool is_settled(std::string_view id) const;

    // True when all active channels touched in the current or previous frame
    // have reached their targets (used by Luau `anim.settled()`).
    bool all_settled_recent() const;

    // True when all active channels touched during the current frame have
    // reached their targets (reported on UiFrameResult::anim_settled).
    bool all_settled_current_frame() const;

private:
    struct Channel {
        std::string id;
        double start = 0.0;
        double current = 0.0;
        double target = 0.0;
        double elapsed = 0.0;
        double duration = AnimOptions::kDefaultDuration;
        double epsilon = AnimOptions::kDefaultEpsilon;
        AnimCurve curve = AnimCurve::OutCubic;
        bool settled = true;
        std::uint64_t last_touched_frame = 0;
        std::uint64_t last_advanced_frame = 0;
    };

    void remove_from_unsettled(const Channel& ch);
    void add_to_unsettled(const Channel& ch);
    void evict_to_fit(std::size_t target_capacity);
    void advance_channel(Channel& ch);

    std::size_t max_channels_ = limits::kAnimChannelsMax;
    std::uint64_t frame_seq_ = 0;
    double frame_dt_ = 0.0;
    std::size_t unsettled_curr_ = 0;
    std::size_t unsettled_prev_ = 0;

    // Front = most recently touched; back = least recently touched.
    std::list<Channel> lru_;
    // Keys point to Channel::id stored inside lru_ nodes; entries are always
    // erased from index_ before their list node is destroyed.
    std::unordered_map<std::string_view, std::list<Channel>::iterator> index_;
};

// Registers the read-only global `anim` table on a Luau VM state.
void register_anim_module(lua_State* L);

}  // namespace caliper_ui
