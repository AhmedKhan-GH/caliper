#include "feed_provider_linux.h"
#include "feed_store.h"

#include <dlfcn.h>
#include <glob.h>

#include <charconv>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace caliper_host {
namespace {

bool read_unsigned(std::istream& input, uint64_t& value) {
    std::string token;
    if (!(input >> token)) return false;
    const auto end = token.data() + token.size();
    const auto result = std::from_chars(token.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

std::optional<uint64_t> read_hwmon_value(std::istream& input) {
    uint64_t value = 0;
    if (!read_unsigned(input, value)) return std::nullopt;
    input >> std::ws;
    if (!input.eof() || input.bad()) return std::nullopt;
    return value;
}

}  // namespace

namespace linux_feed {

std::optional<CpuTicks> read_cpu_ticks(std::istream& input) {
    std::string line, label;
    if (!std::getline(input, line)) return std::nullopt;
    std::istringstream row(line);
    if (!(row >> label) || label != "cpu") return std::nullopt;

    // Guest ticks are already part of user and nice.
    CpuTicks ticks{};
    for (auto& tick : ticks) {
        if (!read_unsigned(row, tick)) return std::nullopt;
    }
    return ticks;
}

std::optional<float> cpu_utilization(const CpuTicks& previous, const CpuTicks& current) {
    constexpr size_t kIdle = 3, kIoWait = 4;
    double total = 0, busy = 0;
    for (size_t i = 0; i < current.size(); ++i) {
        if (current[i] < previous[i]) return std::nullopt;
        const auto delta = static_cast<double>(current[i] - previous[i]);
        total += delta;
        if (i != kIdle && i != kIoWait) busy += delta;
    }
    if (total == 0) return std::nullopt;
    return static_cast<float>(100.0 * busy / total);
}

std::optional<float> read_memory_used(std::istream& input) {
    std::optional<uint64_t> total, available;
    std::string line;
    while (std::getline(input, line)) {
        const bool is_total = line.starts_with("MemTotal:");
        if (!is_total && !line.starts_with("MemAvailable:")) continue;

        std::istringstream field(line.substr(line.find(':') + 1));
        uint64_t value = 0;
        std::string units, extra;
        if (!read_unsigned(field, value) || !(field >> units) || units != "kB" || (field >> extra))
            return std::nullopt;
        (is_total ? total : available) = value;
        if (total && available) break;
    }
    if (!total || !available || *total == 0 || *available > *total) return std::nullopt;
    return static_cast<float>(100.0 * static_cast<double>(*total - *available) / *total);
}

std::optional<float> read_fan_rpm(std::istream& input, std::istream* fault) {
    if (fault) {
        const auto status = read_hwmon_value(*fault);
        if (!status || *status != 0) return std::nullopt;
    }
    const auto rpm = read_hwmon_value(input);
    if (!rpm) return std::nullopt;
    return static_cast<float>(*rpm);
}

}  // namespace linux_feed

namespace {

using Clock = std::chrono::steady_clock;
constexpr float kSampleHz = 10.0f;
constexpr auto kSamplePeriod = std::chrono::milliseconds(100);
constexpr uint32_t kRingCapacity = 4096;
constexpr char kCpuId[] = "sys.cpu.util";

int64_t timestamp(Clock::time_point time) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}

std::optional<linux_feed::CpuTicks> read_cpu() {
    std::ifstream input("/proc/stat");
    return linux_feed::read_cpu_ticks(input);
}

std::optional<float> read_memory() {
    std::ifstream input("/proc/meminfo");
    return linux_feed::read_memory_used(input);
}

std::optional<float> read_hwmon_fan(const std::string& path) {
    const auto fault_path = path.substr(0, path.rfind('_')) + "_fault";
    std::ifstream fault(fault_path);
    if (!fault.is_open()) {
        std::error_code error;
        const auto status = std::filesystem::symlink_status(fault_path, error);
        if (status.type() != std::filesystem::file_type::not_found) return std::nullopt;
    }
    std::ifstream input(path);
    return linux_feed::read_fan_rpm(input, fault.is_open() ? &fault : nullptr);
}

// Minimal NVML ABI. The driver supplies these symbols at runtime.
using NvmlDevice = struct nvmlDevice_st*;
struct NvmlUtilization { unsigned int gpu, memory; };
constexpr int kNvmlTemperatureGpu = 0;

struct Nvml {
    void* library = nullptr;
    bool initialized = false;
    NvmlDevice device = nullptr;
    int (*shutdown)() = nullptr;
    int (*utilization)(NvmlDevice, NvmlUtilization*) = nullptr;
    int (*temperature)(NvmlDevice, int, unsigned int*) = nullptr;
    int (*power_usage)(NvmlDevice, unsigned int*) = nullptr;

    ~Nvml() {
        if (initialized) shutdown();
        if (library) dlclose(library);
    }

    template <class Function>
    Function symbol(const char* name) const {
        return reinterpret_cast<Function>(dlsym(library, name));
    }

    void open() {
        library = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!library) return;
        const auto init = symbol<int (*)()>("nvmlInit_v2");
        shutdown = symbol<decltype(shutdown)>("nvmlShutdown");
        const auto handle = symbol<int (*)(unsigned int, NvmlDevice*)>("nvmlDeviceGetHandleByIndex_v2");
        if (!init || !shutdown || !handle || init() != 0) return;
        initialized = true;
        NvmlDevice first = nullptr;
        if (handle(0, &first) != 0 || !first) return;
        device = first;

        utilization = symbol<decltype(utilization)>("nvmlDeviceGetUtilizationRates");
        temperature = symbol<decltype(temperature)>("nvmlDeviceGetTemperature");
        power_usage = symbol<decltype(power_usage)>("nvmlDeviceGetPowerUsage");
    }
};

class Provider {
public:
    Provider(FeedStore& store, linux_feed::ReadCpu read_cpu, linux_feed::ReadMemory read_memory)
        : store_(store), read_cpu_(std::move(read_cpu)), read_memory_(std::move(read_memory)) {}

    bool probe() {
        nvml_.open();
        std::vector<std::string_view> available;
        cpu_ticks_ = read_cpu_();
        if (cpu_ticks_) {
            store_.add_channel(kCpuId, "CPU Utilization", "%", kSampleHz, kRingCapacity);
            available.emplace_back(kCpuId);
        }

        const int64_t time = timestamp(Clock::now());
        for (auto& channel : channels_) {
            channel.initial_value = (this->*channel.read)();
            if (!channel.initial_value) continue;
            store_.add_channel(channel.id, channel.name, channel.units, kSampleHz, kRingCapacity);
            available.emplace_back(channel.id);
        }
        store_.set_available_channels(available);
        for (const auto& channel : channels_) {
            if (channel.initial_value) store_.push(channel.id, time, *channel.initial_value);
        }
        return !available.empty();
    }

    void run(std::stop_token stop) {
        std::mutex mutex;
        std::condition_variable_any wake;
        std::unique_lock lock(mutex);
        auto next = Clock::now() + kSamplePeriod;
        while (!stop.stop_requested()) {
            wake.wait_until(lock, stop, next, [] { return false; });
            if (stop.stop_requested()) break;

            const auto now = Clock::now();
            const int64_t time = timestamp(now);
            if (cpu_ticks_) {
                if (auto ticks = read_cpu_()) {
                    const auto value = linux_feed::cpu_utilization(*cpu_ticks_, *ticks);
                    // Use the latest counters as the baseline after a reset.
                    cpu_ticks_ = ticks;
                    if (value) store_.push(kCpuId, time, *value);
                }
            }
            for (const auto& channel : channels_) {
                if (!channel.initial_value) continue;
                if (const auto value = (this->*channel.read)())
                    store_.push(channel.id, time, *value);
            }
            next = now + kSamplePeriod;
        }
    }

private:
    std::optional<float> memory_used() {
        return read_memory_();
    }

    std::optional<float> fan_rpm() {
        if (!fan_path_.empty()) return read_hwmon_fan(fan_path_);
        // glob sorts the paths. Keep the first readable input for this run.
        struct FanPaths {
            glob_t matches{};
            ~FanPaths() { globfree(&matches); }
        } paths;
        if (glob("/sys/class/hwmon/hwmon*/fan[0-9]*_input", 0, nullptr, &paths.matches) != 0)
            return std::nullopt;
        for (size_t i = 0; i < paths.matches.gl_pathc; ++i) {
            const char* path = paths.matches.gl_pathv[i];
            if (const auto value = read_hwmon_fan(path)) {
                fan_path_ = path;
                return value;
            }
        }
        return std::nullopt;
    }

    std::optional<float> gpu_utilization() {
        NvmlUtilization value{};
        if (!nvml_.utilization || nvml_.utilization(nvml_.device, &value) != 0 || value.gpu > 100)
            return std::nullopt;
        return static_cast<float>(value.gpu);
    }

    std::optional<float> gpu_temperature() {
        unsigned int degrees = 0;
        if (!nvml_.temperature || nvml_.temperature(nvml_.device, kNvmlTemperatureGpu, &degrees) != 0)
            return std::nullopt;
        return static_cast<float>(degrees);
    }

    std::optional<float> gpu_power() {
        unsigned int milliwatts = 0;
        if (!nvml_.power_usage || nvml_.power_usage(nvml_.device, &milliwatts) != 0)
            return std::nullopt;
        return static_cast<float>(milliwatts / 1000.0);
    }

    FeedStore& store_;
    linux_feed::ReadCpu read_cpu_;
    linux_feed::ReadMemory read_memory_;
    std::optional<linux_feed::CpuTicks> cpu_ticks_;
    std::string fan_path_;
    Nvml nvml_;

    struct Channel {
        const char* id;
        const char* name;
        const char* units;
        std::optional<float> (Provider::*read)();
        std::optional<float> initial_value{};
    };
    Channel channels_[5] = {
        {"sys.mem.used", "Memory Used", "%", &Provider::memory_used},
        {"sys.fan.rpm", "Fan Speed", "rpm", &Provider::fan_rpm},
        {"sys.gpu.util", "GPU Utilization", "%", &Provider::gpu_utilization},
        {"sys.gpu.temp", "GPU Temperature", "degC", &Provider::gpu_temperature},
        {"sys.gpu.power", "GPU Power", "W", &Provider::gpu_power},
    };
};

std::jthread& sampler() {
    static std::jthread thread;
    return thread;
}

}  // namespace

void linux_feed::start(FeedStore& store, ReadCpu cpu, ReadMemory memory) {
    if (sampler().joinable()) return;
    auto provider = std::make_unique<Provider>(store, std::move(cpu), std::move(memory));
    if (provider->probe()) {
        sampler() = std::jthread([provider = std::move(provider)](std::stop_token stop) {
            provider->run(stop);
        });
    }
}

void feed_provider_start(FeedStore& store) {
    linux_feed::start(store, read_cpu, read_memory);
}

void feed_provider_stop() {
    sampler() = std::jthread{};
}

}  // namespace caliper_host
