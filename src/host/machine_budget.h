#pragma once
// machine_budget.h: derive host memory budgets from this machine's physical
// RAM and GPU memory, instead of fixed guesses about how large the machine is.
//
// Each budget rule has a fraction of physical RAM and a floor (the previous
// fixed limit, so a small machine or one whose RAM cannot be read behaves as
// before), with NO upper ceiling: a 64 GiB, 256 GiB, or 1 TiB host scales its
// queues and history proportionally rather than encoding a guess about machine
// size. Every rule accepts an environment variable override parsed with
// parse_byte_size(); an invalid value logs one stderr line and falls back to
// the computed default.
//
// Header-only C++17, zero framework/toolkit link requirements:
//   - macOS: sysctlbyname("hw.memsize") for RAM; dlopen(Metal.framework +
//     libobjc.A.dylib) for recommendedMaxWorkingSetSize / maxBufferLength so
//     plain .cpp translation units need no Objective-C++ or -framework Metal.
//   - Linux: sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGE_SIZE), capped by
//     cgroup v2 memory.max when smaller; dlopen("libcuda.so.1") for CUDA VRAM.
//   - Windows: forward-declared Win32 kernel32 symbols without including
//     <windows.h>, using exact SDK parameter tags so translation units that
//     also include <windows.h> or <winsock2.h> compile cleanly.
//   - Emscripten: returns 0 for RAM and GPU probes so the floors apply.
#include "env_gen.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

#if defined(__EMSCRIPTEN__)
// WebAssembly has no physical RAM or native GPU query; floors apply.
#elif defined(__APPLE__)
#include <dlfcn.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(_WIN32)
// Forward-declare Win32 types and kernel32 functions without including
// <windows.h> (the duckdb_sizing.h / vulkan_renderer.cpp discipline). Using
// the exact SDK struct tags (`struct _MEMORYSTATUSEX`, `struct HINSTANCE__`)
// keeps these declarations identical to <windows.h> so translation units that
// also include <windows.h> or <winsock2.h> before or after this header
// compile cleanly.
struct _MEMORYSTATUSEX;
struct HINSTANCE__;
struct CaliperMemoryStatusEx {
    unsigned long dwLength;
    unsigned long dwMemoryLoad;
    unsigned long long ullTotalPhys;
    unsigned long long ullAvailPhys;
    unsigned long long ullTotalPageFile;
    unsigned long long ullAvailPageFile;
    unsigned long long ullTotalVirtual;
    unsigned long long ullAvailVirtual;
    unsigned long long ullAvailExtendedVirtual;
};
extern "C" {
__declspec(dllimport) int __stdcall GlobalMemoryStatusEx(struct _MEMORYSTATUSEX* lpBuffer);
__declspec(dllimport) struct HINSTANCE__* __stdcall GetModuleHandleA(const char* lpModuleName);
__declspec(dllimport) struct HINSTANCE__* __stdcall LoadLibraryA(const char* lpLibFileName);
__declspec(dllimport) int __stdcall FreeLibrary(struct HINSTANCE__* hLibModule);
#if defined(_WIN64)
__declspec(dllimport) __int64 (__stdcall* __stdcall GetProcAddress(
    struct HINSTANCE__* hModule, const char* lpProcName))();
#else
__declspec(dllimport) int (__stdcall* __stdcall GetProcAddress(
    struct HINSTANCE__* hModule, const char* lpProcName))();
#endif
}
#elif defined(__linux__)
#include "renderer/cuda_driver.h"
#include <unistd.h>
#else
#include <unistd.h>
#endif

namespace caliper_host {

// Physical memory and GPU device memory reported by the host platform.
// A numeric RAM cap can be zero. An absent capacity means the probe failed.
// GPU fields use zero for an unknown device capacity.
struct MachineMemory {
    std::optional<uint64_t> ram_bytes;
    uint64_t metal_working_set_bytes = 0;
    uint64_t metal_max_buffer_bytes = 0;
    uint64_t cuda_total_bytes = 0;
    bool cuda_shared_physical_memory = false;
};

// Parses a positive byte size string: a plain unsigned decimal integer (bytes)
// or an integer with optional horizontal whitespace and a case-insensitive
// suffix: B, KB (10^3), MB (10^6), GB (10^9), TB (10^12), KiB (2^10),
// MiB (2^20), GiB (2^30), TiB (2^40). Rejects null, empty, zero, negative,
// overflow, unknown units, or trailing junk.
inline bool parse_byte_size(const char* text, uint64_t* out) {
    if (!text) return false;
    const char* p = text;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p < '0' || *p > '9') return false;

    uint64_t value = 0;
    while (*p >= '0' && *p <= '9') {
        const uint64_t digit = static_cast<uint64_t>(*p - '0');
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10ull) return false;
        value = value * 10ull + digit;
        ++p;
    }
    if (value == 0) return false;

    while (*p == ' ' || *p == '\t') ++p;

    char unit[8] = {};
    size_t ulen = 0;
    while ((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z')) {
        if (ulen + 1 >= sizeof(unit)) return false;
        unit[ulen++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
        ++p;
    }
    unit[ulen] = '\0';

    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p != '\0') return false;

    uint64_t mult = 1;
    if (ulen == 0 || std::strcmp(unit, "b") == 0) {
        mult = 1ull;
    } else if (std::strcmp(unit, "kb") == 0) {
        mult = 1000ull;
    } else if (std::strcmp(unit, "mb") == 0) {
        mult = 1000ull * 1000ull;
    } else if (std::strcmp(unit, "gb") == 0) {
        mult = 1000ull * 1000ull * 1000ull;
    } else if (std::strcmp(unit, "tb") == 0) {
        mult = 1000ull * 1000ull * 1000ull * 1000ull;
    } else if (std::strcmp(unit, "kib") == 0) {
        mult = 1ull << 10;
    } else if (std::strcmp(unit, "mib") == 0) {
        mult = 1ull << 20;
    } else if (std::strcmp(unit, "gib") == 0) {
        mult = 1ull << 30;
    } else if (std::strcmp(unit, "tib") == 0) {
        mult = 1ull << 40;
    } else {
        return false;
    }

    if (value > std::numeric_limits<uint64_t>::max() / mult) return false;
    if (out) *out = value * mult;
    return true;
}

// Linux reports unsigned decimal amounts. Zero is valid, "max" is unlimited.
inline std::optional<uint64_t> parse_linux_memory_value(std::string_view content) {
    size_t start = 0;
    while (start < content.size() &&
           (content[start] == ' ' || content[start] == '\t' ||
            content[start] == '\r' || content[start] == '\n')) {
        ++start;
    }
    size_t end = content.size();
    while (end > start &&
           (content[end - 1] == ' ' || content[end - 1] == '\t' ||
            content[end - 1] == '\r' || content[end - 1] == '\n')) {
        --end;
    }
    const std::string_view trimmed = content.substr(start, end - start);
    if (trimmed.empty()) return std::nullopt;

    uint64_t value = 0;
    for (char ch : trimmed) {
        if (ch < '0' || ch > '9') return std::nullopt;
        const uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10ull) return std::nullopt;
        value = value * 10ull + digit;
    }
    return value;
}

namespace machine_budget_detail {

// Extracts the cgroup v2 relative path from `/proc/self/cgroup` content
// (the unified hierarchy entry prefixed by "0::"). Empty when absent.
inline std::string parse_cgroup_v2_path(std::string_view proc_self_cgroup) {
    size_t pos = 0;
    while (pos < proc_self_cgroup.size()) {
        size_t nl = proc_self_cgroup.find('\n', pos);
        if (nl == std::string_view::npos) nl = proc_self_cgroup.size();
        std::string_view line = proc_self_cgroup.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.size() >= 3 && line.compare(0, 3, "0::") == 0) {
            return std::string(line.substr(3));
        }
        pos = nl + 1;
    }
    return {};
}

inline std::string read_small_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Capacity and available space can have different limiting ancestors.
template <class Read, class Visit>
inline void visit_linux_cgroup_limits(const Read& read, Visit visit) {
    std::string cur = parse_cgroup_v2_path(read("/proc/self/cgroup"));
    if (!cur.empty() && cur.front() != '/') cur.insert(0, "/");
    while (!cur.empty() && cur.back() == '/') cur.pop_back();
    for (;;) {
        const std::string dir = "/sys/fs/cgroup" + cur;
        if (auto cap = parse_linux_memory_value(read(dir + "/memory.max"))) visit(dir, *cap);
        if (cur.empty()) break;
        cur.erase(cur.rfind('/'));
    }
}

template <class Read>
inline std::optional<uint64_t> linux_ram_capacity(uint64_t host_ram, const Read& read) {
    std::optional<uint64_t> capacity;
    if (host_ram) capacity = host_ram;
    visit_linux_cgroup_limits(read, [&](const std::string&, uint64_t cap) {
        if (!capacity || cap < *capacity) capacity = cap;
    });
    return capacity;
}

template <class Read>
inline std::optional<uint64_t> linux_available_memory_bytes(const Read& read) {
    std::optional<uint64_t> available;
    std::istringstream info(read("/proc/meminfo"));
    std::string line;
    while (std::getline(info, line)) {
        if (line.compare(0, 13, "MemAvailable:") != 0) continue;
        std::istringstream fields(line);
        std::string key, value, unit, extra;
        if (fields >> key >> value >> unit && unit == "kB" && !(fields >> extra)) {
            const auto kib = parse_linux_memory_value(value);
            if (kib && *kib <= std::numeric_limits<uint64_t>::max() / 1024) available = *kib * 1024;
        }
        break;
    }
    visit_linux_cgroup_limits(read, [&](const std::string& dir, uint64_t cap) {
        if (cap == 0) {
            available = 0;
        } else if (auto used = parse_linux_memory_value(read(dir + "/memory.current"))) {
            const uint64_t room = cap - std::min(cap, *used);
            if (!available || room < *available) available = room;
        }
    });
    return available;
}

struct GpuProbeResult {
    uint64_t metal_working_set_bytes = 0;
    uint64_t metal_max_buffer_bytes = 0;
    uint64_t cuda_total_bytes = 0;
};

inline const GpuProbeResult& cached_gpu_probe() {
    static const GpuProbeResult cached = [] {
        GpuProbeResult r;
#if defined(__EMSCRIPTEN__)
        // No native GPU probe in WebAssembly.
#elif defined(__APPLE__)
        void* metal = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY);
        void* objc = dlopen("/usr/lib/libobjc.A.dylib", RTLD_LAZY);
        if (metal && objc) {
            using CreateDeviceFn = void* (*)();
            using SelRegisterNameFn = void* (*)(const char*);
            using MsgSendU64Fn = uint64_t (*)(void*, void*);
            using ReleaseFn = void (*)(void*);

            auto create_device = reinterpret_cast<CreateDeviceFn>(dlsym(metal, "MTLCreateSystemDefaultDevice"));
            auto sel_reg = reinterpret_cast<SelRegisterNameFn>(dlsym(objc, "sel_registerName"));
            void* msg_send = dlsym(objc, "objc_msgSend");
            auto release_obj = reinterpret_cast<ReleaseFn>(dlsym(objc, "objc_release"));

            if (create_device && sel_reg && msg_send && release_obj) {
                void* dev = create_device();
                if (dev) {
                    auto send_u64 = reinterpret_cast<MsgSendU64Fn>(msg_send);
                    void* sel_ws = sel_reg("recommendedMaxWorkingSetSize");
                    void* sel_mb = sel_reg("maxBufferLength");
                    if (sel_ws) r.metal_working_set_bytes = send_u64(dev, sel_ws);
                    if (sel_mb) r.metal_max_buffer_bytes = send_u64(dev, sel_mb);
                    release_obj(dev);
                }
            }
        }
#elif defined(_WIN32)
        struct HINSTANCE__* cuda = LoadLibraryA("nvcuda.dll");
        if (cuda) {
            using CuInitFn = int(__stdcall*)(unsigned int);
            using CuDeviceTotalMemFn = int(__stdcall*)(size_t*, int);
            auto cu_init = reinterpret_cast<CuInitFn>(GetProcAddress(cuda, "cuInit"));
            auto cu_total = reinterpret_cast<CuDeviceTotalMemFn>(GetProcAddress(cuda, "cuDeviceTotalMem_v2"));
            if (cu_init && cu_total && cu_init(0) == 0) {
                size_t bytes = 0;
                if (cu_total(&bytes, 0) == 0) r.cuda_total_bytes = static_cast<uint64_t>(bytes);
            }
        }
#endif
        return r;
    }();
    return cached;
}

inline uint64_t probe_os_physical_ram_bytes() {
#if defined(__EMSCRIPTEN__)
    return 0;
#elif defined(__APPLE__)
    uint64_t bytes = 0;
    size_t len = sizeof(bytes);
    if (sysctlbyname("hw.memsize", &bytes, &len, nullptr, 0) != 0) return 0;
    return bytes;
#elif defined(_WIN32)
    CaliperMemoryStatusEx ms{};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(reinterpret_cast<struct _MEMORYSTATUSEX*>(&ms)) ? ms.ullTotalPhys : 0;
#elif defined(__linux__)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page = sysconf(_SC_PAGE_SIZE);
    uint64_t host_ram = 0;
    if (pages > 0 && page > 0) {
        const uint64_t p = static_cast<uint64_t>(pages);
        const uint64_t s = static_cast<uint64_t>(page);
        if (p <= std::numeric_limits<uint64_t>::max() / s) host_ram = p * s;
    }
    return host_ram;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page = sysconf(_SC_PAGE_SIZE);
    return (pages > 0 && page > 0) ? static_cast<uint64_t>(pages) * static_cast<uint64_t>(page) : 0;
#endif
}

// Total usable physical RAM in bytes (capped by cgroup v2 memory.max on
// Linux). Overridable via CALIPER_MACHINE_RAM_BYTES for testing and expert
// sizing; an invalid override logs one stderr line and falls back to the OS.
inline std::optional<uint64_t> ram_capacity_bytes() {
    if (const char* v = std::getenv(caliper_env::kMachineRamBytes); v && *v) {
        uint64_t parsed = 0;
        if (parse_byte_size(v, &parsed)) return parsed;
        std::fprintf(stderr,
                     "[budget] ignoring %s=\"%s\" "
                     "(want positive byte size, e.g. \"64GiB\"); using detected physical RAM\n",
                     caliper_env::kMachineRamBytes, v);
    }
    const uint64_t host_ram = probe_os_physical_ram_bytes();
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
    return linux_ram_capacity(host_ram, read_small_file);
#else
    return host_ram ? std::optional{host_ram} : std::nullopt;
#endif
}

}  // namespace machine_budget_detail

inline uint64_t physical_ram_bytes() {
    return machine_budget_detail::ram_capacity_bytes().value_or(0);
}

// The default GPU capacity is cached. Linux callers with a CUDA ordinal
// can select that device. The GPU bytes override changes the reported
// capacity and leaves the Linux device attributes intact.
inline MachineMemory machine_memory([[maybe_unused]] int cuda_ordinal = 0) {
    MachineMemory m;
    m.ram_bytes = machine_budget_detail::ram_capacity_bytes();
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
    const auto cuda = cuda_ordinal == 0 ? cudadrv::default_device_probe() : cudadrv::query_device(cuda_ordinal);
    m.cuda_shared_physical_memory = cuda.shared_physical_memory;
#endif
    if (const char* v = std::getenv(caliper_env::kGpuMemoryBytes); v && *v) {
        uint64_t parsed = 0;
        if (parse_byte_size(v, &parsed)) {
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
            m.metal_working_set_bytes = parsed;
            m.metal_max_buffer_bytes = parsed;
#else
            m.cuda_total_bytes = parsed;
#endif
            return m;
        }
        std::fprintf(stderr,
                     "[budget] ignoring %s=\"%s\" "
                     "(want positive byte size, e.g. \"16GiB\"); using detected GPU memory\n",
                     caliper_env::kGpuMemoryBytes, v);
    }
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
    m.cuda_total_bytes = cuda.total_bytes;
#else
    const auto& gpu = machine_budget_detail::cached_gpu_probe();
    m.metal_working_set_bytes = gpu.metal_working_set_bytes;
    m.metal_max_buffer_bytes = gpu.metal_max_buffer_bytes;
    m.cuda_total_bytes = gpu.cuda_total_bytes;
#endif
    return m;
}

// A RAM-share budget rule: `max(floor_bytes, floor(ram_bytes * share))`, with
// no artificial upper ceiling and an environment variable override.
struct BudgetShareRule {
    double share;
    uint64_t floor_bytes;
    const char* env_var;
};

// Pure budget derivation from physical RAM without consulting the environment.
inline uint64_t derive_ram_share(const BudgetShareRule& rule, uint64_t ram_bytes) {
    if (ram_bytes == 0 || !(rule.share > 0.0) || !std::isfinite(rule.share)) return rule.floor_bytes;
    const double scaled = static_cast<double>(ram_bytes) * rule.share;
    if (!(scaled > 0.0) || !std::isfinite(scaled)) return rule.floor_bytes;
    if (scaled >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return std::max(rule.floor_bytes, static_cast<uint64_t>(scaled));
}

// Resolves a budget rule against `ram_bytes`, honoring `rule.env_var` when set
// and valid. An invalid override logs one stderr line and returns the computed
// default.
inline uint64_t resolve_ram_budget(const BudgetShareRule& rule,
                                   uint64_t ram_bytes = physical_ram_bytes()) {
    const uint64_t fallback = derive_ram_share(rule, ram_bytes);
    if (rule.env_var && *rule.env_var) {
        if (const char* v = std::getenv(rule.env_var); v && *v) {
            uint64_t parsed = 0;
            if (parse_byte_size(v, &parsed)) return parsed;
            std::fprintf(stderr,
                         "[budget] ignoring %s=\"%s\" (want positive byte size, e.g. \"2GiB\"); "
                         "using %llu\n",
                         rule.env_var, v, static_cast<unsigned long long>(fallback));
        }
    }
    return fallback;
}

// ---- named budget rules ----------------------------------------------------------------

// StepHistory total budget: 2% of physical RAM; floor is the previous fixed
// 768 MiB (512 MiB published resources + 256 MiB step sources).
inline constexpr BudgetShareRule kHistoryBudgetRule{
    0.02,
    768ull << 20,
    caliper_env::kHistoryBudget,
};

// WebSocket per-connection send queue budget: 1% of physical RAM; floor is the
// previous fixed 512 MiB (8 max-size 64 MiB frames).
inline constexpr BudgetShareRule kWsQueueBudgetRule{
    0.01,
    512ull << 20,
    caliper_env::kWsQueueBytes,
};

// Hub per-connection send queue budget: 0.5% of physical RAM; floor is the
// previous fixed 160 MiB.
inline constexpr BudgetShareRule kHubQueueBudgetRule{
    0.005,
    160ull << 20,
    caliper_env::kHubQueueBytes,
};

// Hub retained snapshots, series, scene state, and resources budget: 2% of
// physical RAM; floor is the previous fixed 1 GiB.
inline constexpr BudgetShareRule kHubRetainedBudgetRule{
    0.02,
    1ull << 30,
    caliper_env::kHubRetainedBytes,
};

// ACP JSON-RPC outgoing queue budget: 0.2% of physical RAM; floor is the
// previous fixed 64 MiB (8 max-size 8 MiB JSON-RPC lines).
inline constexpr BudgetShareRule kAcpQueueBudgetRule{
    0.002,
    64ull << 20,
    caliper_env::kAcpQueueBytes,
};

// Native Python sender control-frame queue budget: 0.1% of physical RAM; floor
// is the previous fixed 16 MiB (2 chunked 8 MiB resource parts).
inline constexpr BudgetShareRule kControlQueueBudgetRule{
    0.001,
    16ull << 20,
    caliper_env::kControlQueueBytes,
};

// Combined CPU and CUDA budget on a device that shares physical memory with
// the host: 80% of the RAM capacity. The 1 GiB value is the result when the
// capacity is unknown.
inline constexpr BudgetShareRule kSharedPoolBudgetRule{
    0.80,
    1ull << 30,
    caliper_env::kInterpMemoryBudget,
};

inline uint64_t history_budget_bytes(uint64_t ram_bytes = physical_ram_bytes()) {
    return resolve_ram_budget(kHistoryBudgetRule, ram_bytes);
}

inline uint64_t ws_queue_budget_bytes(uint64_t ram_bytes = physical_ram_bytes()) {
    return resolve_ram_budget(kWsQueueBudgetRule, ram_bytes);
}

inline uint64_t hub_queue_budget_bytes(uint64_t ram_bytes = physical_ram_bytes()) {
    return resolve_ram_budget(kHubQueueBudgetRule, ram_bytes);
}

inline uint64_t hub_retained_budget_bytes(uint64_t ram_bytes = physical_ram_bytes()) {
    return resolve_ram_budget(kHubRetainedBudgetRule, ram_bytes);
}

inline uint64_t acp_queue_budget_bytes(uint64_t ram_bytes = physical_ram_bytes()) {
    return resolve_ram_budget(kAcpQueueBudgetRule, ram_bytes);
}

inline uint64_t control_queue_budget_bytes(uint64_t ram_bytes = physical_ram_bytes()) {
    return resolve_ram_budget(kControlQueueBudgetRule, ram_bytes);
}

// Snapshot of all machine-derived budgets for a given MachineMemory.
struct MachineBudget {
    MachineMemory memory;
    uint64_t history_bytes = 0;
    uint64_t ws_queue_bytes = 0;
    uint64_t hub_queue_bytes = 0;
    uint64_t hub_retained_bytes = 0;
    uint64_t acp_queue_bytes = 0;
    uint64_t control_queue_bytes = 0;
    std::optional<uint64_t> shared_limit_bytes;

    static MachineBudget for_memory(const MachineMemory& mem) {
        MachineBudget b;
        b.memory = mem;
        const uint64_t ram = mem.ram_bytes.value_or(0);
        b.history_bytes = history_budget_bytes(ram);
        b.ws_queue_bytes = ws_queue_budget_bytes(ram);
        b.hub_queue_bytes = hub_queue_budget_bytes(ram);
        b.hub_retained_bytes = hub_retained_budget_bytes(ram);
        b.acp_queue_bytes = acp_queue_budget_bytes(ram);
        b.control_queue_bytes = control_queue_budget_bytes(ram);
        if (mem.cuda_shared_physical_memory) {
            // The same rule as interp_host_budget_bytes in Caliper Py. The
            // floor applies only when the capacity is unknown, so a known
            // capacity of zero gives a limit of zero.
            BudgetShareRule rule = kSharedPoolBudgetRule;
            if (mem.ram_bytes) rule.floor_bytes = 0;
            b.shared_limit_bytes = resolve_ram_budget(rule, ram);
        }
        return b;
    }

    // Room for an increase. Resident mappings already count in RSS. The OS
    // and cgroup readings already reflect current usage, so subtract it only
    // from the process limit. Separate devices have no shared limit.
    template <class Read = decltype(&machine_budget_detail::read_small_file)>
    std::optional<uint64_t> shared_headroom_bytes(uint64_t rss, uint64_t cuda_reserved,
                                                  Read read = machine_budget_detail::read_small_file) const {
        if (!shared_limit_bytes) return std::nullopt;
        if (rss >= *shared_limit_bytes || cuda_reserved >= *shared_limit_bytes - rss) return 0;
        const uint64_t room = *shared_limit_bytes - rss - cuda_reserved;
        const auto available = machine_budget_detail::linux_available_memory_bytes(read);
        return available ? std::min(room, *available) : room;
    }

    static MachineBudget current() { return for_memory(machine_memory()); }
};

}  // namespace caliper_host
