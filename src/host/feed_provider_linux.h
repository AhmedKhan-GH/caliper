#pragma once

#include <array>
#include <cstdint>
#include <iosfwd>
#include <optional>

namespace caliper_host {

class FeedStore;

// Probe sensors and start sampling. Call on the host lifecycle thread.
void feed_provider_start(FeedStore& store);

// Stop and join the sampler before the store goes away.
void feed_provider_stop();

namespace linux_feed {

using CpuTicks = std::array<uint64_t, 8>;

std::optional<CpuTicks> read_cpu_ticks(std::istream& input);
std::optional<float> cpu_utilization(const CpuTicks& previous, const CpuTicks& current);
std::optional<float> read_memory_used(std::istream& input);
std::optional<float> read_fan_rpm(std::istream& input);

}  // namespace linux_feed
}  // namespace caliper_host
