#include "alive/heartbeat.h"

#include "live/live_source.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>

namespace caliper_alive {

namespace {

constexpr const char* kDotSep = " \xC2\xB7 ";

std::string trim_copy(std::string_view raw) {
    std::size_t start = 0;
    std::size_t end = raw.size();
    while (start < end && std::isspace(static_cast<unsigned char>(raw[start]))) ++start;
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) --end;
    return std::string(raw.substr(start, end - start));
}

std::string normalize_raw_state(std::string_view raw) {
    const std::string trimmed = trim_copy(raw);
    std::string lower;
    lower.reserve(trimmed.size());
    for (char ch : trimmed) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lower.empty()) return "none";
    return lower;
}

bool is_active_running_state(std::string_view state) {
    return state == "running" || state == "stepping";
}

std::string normalize_display_state(std::string_view raw_state, bool attached, bool producer_alive) {
    if (raw_state == "starting") return "starting";
    if (!attached) return "idle";
    if (!producer_alive) {
        if (raw_state == "finished") return "finished";
        return "disconnected";
    }
    if (raw_state == "running") return "running";
    if (raw_state == "pausing") return "pausing";
    if (raw_state == "paused") return "paused";
    if (raw_state == "stepping") return "stepping";
    if (raw_state == "finished") return "finished";
    return "idle";
}

std::string format_rate(double steps_per_sec) {
    char buf[64];
    if (steps_per_sec < 0.1) {
        std::snprintf(buf, sizeof(buf), "%.2f", steps_per_sec);
    } else if (steps_per_sec < 1000.0) {
        std::snprintf(buf, sizeof(buf), "%.1f", steps_per_sec);
    } else {
        std::snprintf(buf, sizeof(buf), "%.0f", steps_per_sec);
    }
    return buf;
}

std::string format_summary(const HeartbeatSnapshot& snap, std::string_view launch_stage) {
    if (snap.run_state == "starting") {
        if (launch_stage.empty() || normalize_raw_state(launch_stage) == "starting") {
            return "starting";
        }
        return std::string("starting") + kDotSep + std::string(launch_stage);
    }

    std::string out = snap.run_state;
    if (snap.has_step) {
        out += kDotSep;
        out += "step ";
        out += std::to_string(snap.step);
    }
    if (snap.has_rate) {
        out += kDotSep;
        out += format_rate(snap.steps_per_sec);
        out += " steps/s";
    }
    return out;
}

std::int64_t saturating_add_ns(std::int64_t base, std::int64_t delta) {
    if (delta <= 0) return base;
    if (base > std::numeric_limits<std::int64_t>::max() - delta) {
        return std::numeric_limits<std::int64_t>::max();
    }
    return base + delta;
}

}  // namespace

HeartbeatInput heartbeat_from_live(const caliper_live::Controls& ctl,
                                   bool attached,
                                   bool producer_alive,
                                   std::int64_t now_ns,
                                   bool launch_active,
                                   std::string launch_stage) {
    HeartbeatInput input;
    input.run_state = ctl.run_state;
    input.attached = attached;
    input.producer_alive = producer_alive;
    input.has_step = ctl.has_step;
    constexpr std::uint64_t kMaxSigned = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    input.step = ctl.step > kMaxSigned ? std::numeric_limits<std::int64_t>::max()
                                       : static_cast<std::int64_t>(ctl.step);
    input.now_ns = now_ns;
    input.launch_active = launch_active;
    input.launch_stage = std::move(launch_stage);
    return input;
}

HeartbeatSnapshot HeartbeatTracker::update(const HeartbeatInput& input) {
    const std::string raw = normalize_raw_state(input.run_state);
    const bool active_running_step =
        input.attached && input.producer_alive && is_active_running_state(raw) && input.has_step;
    const bool in_launch =
        (raw == "starting") || (input.launch_active && !active_running_step);

    attached_ = input.attached;
    producer_alive_ = input.producer_alive;
    raw_state_ = raw;

    if (in_launch) {
        display_state_ = "starting";
        launch_stage_ = trim_copy(input.launch_stage);
        has_last_step_ = false;
        last_step_ = 0;
        pulse_active_ = false;
        last_pulse_ns_ = 0;
        has_break_ = false;
        break_until_ns_ = 0;
        arrivals_.clear();
        return snapshot(input.now_ns);
    }

    launch_stage_.clear();
    const bool active_stepping = input.attached && input.producer_alive && is_active_running_state(raw);
    display_state_ = normalize_display_state(raw, input.attached, input.producer_alive);

    if (!input.attached) {
        has_last_step_ = false;
        last_step_ = 0;
        pulse_active_ = false;
        last_pulse_ns_ = 0;
        has_break_ = false;
        break_until_ns_ = 0;
        arrivals_.clear();
        return snapshot(input.now_ns);
    }

    if (!active_stepping) {
        arrivals_.clear();
        pulse_active_ = false;
        last_pulse_ns_ = 0;
        has_break_ = false;
        break_until_ns_ = 0;
    }

    if (!input.has_step) {
        has_last_step_ = false;
        last_step_ = 0;
        pulse_active_ = false;
        last_pulse_ns_ = 0;
        has_break_ = false;
        break_until_ns_ = 0;
        arrivals_.clear();
        return snapshot(input.now_ns);
    }

    const bool first_step = !has_last_step_;
    const bool step_changed = first_step || input.step != last_step_;
    if (step_changed) {
        const bool step_reset = !first_step && input.step < last_step_;
        const bool step_advanced = !first_step && input.step > last_step_;

        if (step_reset) {
            arrivals_.clear();
        }

        has_last_step_ = true;
        last_step_ = input.step;

        if (active_stepping) {
            if (!arrivals_.empty() && input.now_ns < arrivals_.back().t_ns) {
                arrivals_.clear();
            }
            if (arrivals_.size() >= kMaxArrivals) {
                arrivals_.pop_front();
            }
            arrivals_.push_back(Arrival{input.now_ns, input.step});
            ++received_steps_;

            // Pure Data (Pd) [bng] flash/break rule (250 ms hold, 50 ms break):
            // 1. Inside a 50 ms dark break: keep dark until break ends.
            // 2. Inside an active flash (< 250 ms):
            //    - < 50 ms elapsed: keep current flash alive across frames.
            //    - >= 50 ms elapsed: break the flash and enforce a 50 ms dark gap.
            // 3. Otherwise: start a new flash at now_ns.
            if (has_break_ && input.now_ns < break_until_ns_) {
                pulse_active_ = false;
            } else {
                has_break_ = false;
                if (pulse_active_ && input.now_ns >= last_pulse_ns_) {
                    const std::uint64_t elapsed_ns =
                        static_cast<std::uint64_t>(input.now_ns) -
                        static_cast<std::uint64_t>(last_pulse_ns_);
                    if (elapsed_ns < static_cast<std::uint64_t>(kStepPulseHoldNs)) {
                        if (elapsed_ns < static_cast<std::uint64_t>(kStepPulseBreakNs)) {
                            // Keep current flash visible for at least 50 ms.
                        } else {
                            // Break active flash into a 50 ms dark gap so fast step rates
                            // visibly re-pulse on real step arrivals.
                            pulse_active_ = false;
                            has_break_ = true;
                            break_until_ns_ = saturating_add_ns(input.now_ns, kStepPulseBreakNs);
                        }
                    } else {
                        pulse_active_ = true;
                        last_pulse_ns_ = input.now_ns;
                    }
                } else {
                    pulse_active_ = true;
                    last_pulse_ns_ = input.now_ns;
                }
            }
        } else if (step_advanced && input.producer_alive) {
            ++received_steps_;
        }
    }

    return snapshot(input.now_ns);
}

HeartbeatSnapshot HeartbeatTracker::snapshot(std::int64_t now_ns) const {
    HeartbeatSnapshot snap;
    snap.run_state = display_state_;
    snap.has_step = (display_state_ != "starting") && attached_ && has_last_step_;
    snap.step = snap.has_step ? last_step_ : 0;
    snap.received_steps = received_steps_;
    snap.pulse = pulse_intensity(now_ns);

    if (attached_ && producer_alive_ && is_active_running_state(display_state_) && arrivals_.size() >= 2) {
        const Arrival& oldest = arrivals_.front();
        const Arrival& newest = arrivals_.back();
        if (newest.t_ns > oldest.t_ns && newest.step > oldest.step) {
            const std::uint64_t dt_ns =
                static_cast<std::uint64_t>(newest.t_ns) - static_cast<std::uint64_t>(oldest.t_ns);
            const std::uint64_t dstep =
                static_cast<std::uint64_t>(newest.step) - static_cast<std::uint64_t>(oldest.step);
            const double dt_s = static_cast<double>(dt_ns) * 1e-9;
            const double rate = static_cast<double>(dstep) / dt_s;
            if (std::isfinite(rate) && rate > 0.0) {
                snap.has_rate = true;
                snap.steps_per_sec = rate;
            }
        }
    }

    snap.summary_text = format_summary(snap, launch_stage_);
    return snap;
}

float HeartbeatTracker::pulse_intensity(std::int64_t now_ns) const {
    if (!attached_ || !producer_alive_ || !is_active_running_state(display_state_)) {
        return 0.0f;
    }
    if (!pulse_active_) {
        return 0.0f;
    }
    if (has_break_ && now_ns < break_until_ns_) {
        return 0.0f;
    }
    if (now_ns <= last_pulse_ns_) {
        return 1.0f;
    }
    const std::uint64_t elapsed_ns =
        static_cast<std::uint64_t>(now_ns) - static_cast<std::uint64_t>(last_pulse_ns_);
    if (elapsed_ns >= static_cast<std::uint64_t>(kStepPulseHoldNs)) {
        return 0.0f;
    }
    const float progress = static_cast<float>(elapsed_ns) / static_cast<float>(kStepPulseHoldNs);
    return std::clamp(1.0f - progress, 0.0f, 1.0f);
}

void HeartbeatTracker::reset() {
    attached_ = false;
    producer_alive_ = false;
    raw_state_ = "none";
    display_state_ = "idle";
    launch_stage_.clear();
    has_last_step_ = false;
    last_step_ = 0;
    received_steps_ = 0;
    pulse_active_ = false;
    last_pulse_ns_ = 0;
    has_break_ = false;
    break_until_ns_ = 0;
    arrivals_.clear();
}

}  // namespace caliper_alive
