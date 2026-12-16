#pragma once

#include <array>
#include <cstdint>
#include <functional>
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
using ReadCpu = std::function<std::optional<CpuTicks>()>;
using ReadMemory = std::function<std::optional<float>()>;

// Use the supplied procfs readers for both the probe and the sampler.
void start(FeedStore& store, ReadCpu read_cpu, ReadMemory read_memory);

std::optional<CpuTicks> read_cpu_ticks(std::istream& input);
std::optional<float> cpu_utilization(const CpuTicks& previous, const CpuTicks& current);
std::optional<float> read_memory_used(std::istream& input);
std::optional<float> read_fan_rpm(std::istream& input, std::istream* fault = nullptr);

}  // namespace linux_feed
}  // namespace caliper_host
