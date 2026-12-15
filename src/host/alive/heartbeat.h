#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>

namespace caliper_live {
struct Controls;
}  // namespace caliper_live

namespace caliper_alive {

// Named production app rule: Pure Data (Pd) [bng] flash/break timing
// (pure-data/src/g_all_guis.h & src/g_bang.c:
//  IEM_BNG_DEFAULTHOLDFLASHTIME = 250 ms,
//  IEM_BNG_DEFAULTBREAKFLASHTIME = 50 ms).
inline constexpr std::int64_t kStepPulseHoldNs = 250'000'000LL;
inline constexpr std::int64_t kStepPulseBreakNs = 50'000'000LL;
inline constexpr std::int64_t kStepPulseDecayNs = kStepPulseHoldNs;
inline constexpr std::size_t kHeartbeatMaxArrivals = 32;

struct HeartbeatInput {
    std::string run_state = "none";
    bool attached = false;
    bool producer_alive = false;
    bool has_step = false;
    std::int64_t step = 0;
    std::int64_t now_ns = 0;
    bool launch_active = false;
    std::string launch_stage;
};

struct HeartbeatSnapshot {
    std::string run_state = "idle";
    bool has_step = false;
    std::int64_t step = 0;
    bool has_rate = false;
    double steps_per_sec = 0.0;
    std::uint64_t received_steps = 0;
    float pulse = 0.0f;
    std::string summary_text;
};

HeartbeatInput heartbeat_from_live(const caliper_live::Controls& ctl,
                                   bool attached,
                                   bool producer_alive,
                                   std::int64_t now_ns,
                                   bool launch_active = false,
                                   std::string launch_stage = {});

class HeartbeatTracker {
public:
    static constexpr std::int64_t kStepPulseHoldNs = caliper_alive::kStepPulseHoldNs;
    static constexpr std::int64_t kStepPulseBreakNs = caliper_alive::kStepPulseBreakNs;
    static constexpr std::int64_t kStepPulseDecayNs = caliper_alive::kStepPulseHoldNs;
    static constexpr std::size_t kMaxArrivals = caliper_alive::kHeartbeatMaxArrivals;

    HeartbeatSnapshot update(const HeartbeatInput& input);
    HeartbeatSnapshot snapshot(std::int64_t now_ns) const;
    float pulse_intensity(std::int64_t now_ns) const;
    void reset();

private:
    struct Arrival {
        std::int64_t t_ns = 0;
        std::int64_t step = 0;
    };

    bool attached_ = false;
    bool producer_alive_ = false;
    std::string raw_state_ = "none";
    std::string display_state_ = "idle";
    std::string launch_stage_;
    bool has_last_step_ = false;
    std::int64_t last_step_ = 0;
    std::uint64_t received_steps_ = 0;
    bool pulse_active_ = false;
    std::int64_t last_pulse_ns_ = 0;
    bool has_break_ = false;
    std::int64_t break_until_ns_ = 0;
    std::deque<Arrival> arrivals_;
};

}  // namespace caliper_alive
