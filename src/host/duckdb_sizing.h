#pragma once
// How large the host's three DuckDB stores may grow, as a
// rule over the machine rather than fixed numbers. DuckDB's own defaults are
// ALL hardware threads and 80% of physical RAM — per instance; three of those
// inside a UI host that also runs instrument job threads and libtorch is 3x
// oversubscription and no memory budget at all. Memory is a share of physical
// RAM held between a floor and a ceiling; threads, a share of the cores:
//
//              memory                         threads
//   metrics     2% of RAM in [512MB, 4GB]     cores/4  in [1, 4]
//   artifacts   1% of RAM in [256MB, 2GB]     cores/16 in [1, 2]
//   data       25% of RAM in [2GB, 32GB]      cores/2  in [2, 16]
//
// MB/GB are DuckDB's decimal units. The floors are the fixed limits this rule
// replaced, so a small machine (or one whose RAM can't be read) opens exactly
// as before, and an 8-core machine gets the same 2/1/4 threads; a 64GB Mac
// gets a 17GB data store instead of 2GB.
//
// Overrides: CALIPER_DUCKDB_THREADS and CALIPER_DUCKDB_MEMORY_LIMIT (DuckDB's
// size string, e.g. "4GB") apply to all three; the per-store
// CALIPER_DUCKDB_<METRICS|DATA|ARTIFACTS>_THREADS / _MEMORY_LIMIT win over
// those. An unparsable value falls back to the computed default with one
// stderr line.
//
// DuckDB-free on purpose: duckdb_config.h applies the result to a DBConfig,
// and the tests pin the rule here without DuckDB on their include path.
#include "env_gen.h"
#include "machine_budget.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace caliper_host {

struct DuckDBLimits {
    int64_t     threads;
    std::string memory_limit;   // DuckDB size string ("512MB", "17179MB", ...)
};

// One store's sizing rule (see the table above).
struct DuckDBSizing {
    double  ram_share;           // fraction of physical RAM
    int64_t memory_floor_mb;     // DuckDB MB (10^6 bytes)
    int64_t memory_ceiling_mb;
    int64_t cores_per_thread;    // one DuckDB thread per this many cores
    int64_t threads_floor;
    int64_t threads_ceiling;
};

inline constexpr DuckDBSizing kMetricsDuckDBLimits   {0.02,  512,  4000,  4, 1,  4};
inline constexpr DuckDBSizing kArtifactsDuckDBLimits {0.01,  256,  2000, 16, 1,  2};
inline constexpr DuckDBSizing kDataDuckDBLimits      {0.25, 2000, 32000,  2, 2, 16};
inline constexpr DuckDBSizing kWorkspaceDuckDBLimits {0.10, 1000, 16000,  4, 2,  8};

// What the rule is computed from; 0 = could not be read (the floors apply).
struct MachineResources {
    uint64_t ram_bytes = 0;
    unsigned cores = 0;
};

inline MachineResources machine_resources() {
    return {physical_ram_bytes(), std::thread::hardware_concurrency()};
}

// The limits a store opens with on machine `m`, before any override.
inline DuckDBLimits duckdb_default_limits(const DuckDBSizing& s,
                                          const MachineResources& m) {
    const auto share_mb = static_cast<int64_t>(
        static_cast<double>(m.ram_bytes) * s.ram_share / 1e6);
    const int64_t mb =
        std::clamp(share_mb, s.memory_floor_mb, s.memory_ceiling_mb);
    const int64_t threads =
        std::clamp(static_cast<int64_t>(m.cores) / s.cores_per_thread,
                   s.threads_floor, s.threads_ceiling);
    return {threads, std::to_string(mb) + "MB"};
}

namespace duckdb_config_detail {

inline const char* env_first(const char* a, const char* b) {
    if (a && *a) {
        if (const char* v = std::getenv(a); v && *v) return v;
    }
    if (b && *b) {
        if (const char* v = std::getenv(b); v && *v) return v;
    }
    return nullptr;
}

inline bool parse_threads(const char* s, int64_t& out) {
    char* end = nullptr;
    const long long v = std::strtoll(s, &end, 10);
    if (end == s || *end != '\0' || v < 1 || v > 1024) return false;
    out = v;
    return true;
}

} // namespace duckdb_config_detail

// The limits one store opens with: its defaults, overridden by explicit
// per-store and global environment variable constants.
inline DuckDBLimits duckdb_limits_for(const char* store,
                                      const char* threads_env,
                                      const char* memory_env,
                                      DuckDBLimits defaults) {
    using namespace duckdb_config_detail;
    DuckDBLimits lim = std::move(defaults);
    if (const char* t = env_first(threads_env, caliper_env::kDuckdbThreads)) {
        if (!parse_threads(t, lim.threads))
            std::fprintf(stderr,
                         "[duckdb] %s: ignoring threads override \"%s\" "
                         "(want an integer 1..1024); using %lld\n",
                         store, t, static_cast<long long>(lim.threads));
    }
    if (const char* m = env_first(memory_env, caliper_env::kDuckdbMemoryLimit))
        lim.memory_limit = m;   // validated by DuckDB in duckdb_apply_limits
    return lim;
}

// The limits one store opens with: its defaults, overridden by the environment.
// `store` is the upper-case name ("METRICS", "DATA", or "ARTIFACTS").
inline DuckDBLimits duckdb_limits_for(const char* store, DuckDBLimits defaults) {
    const char* threads_env = nullptr;
    const char* memory_env  = nullptr;
    if (store) {
        const std::string_view key(store);
        if (key == "METRICS") {
            threads_env = caliper_env::kDuckdbMetricsThreads;
            memory_env  = caliper_env::kDuckdbMetricsMemoryLimit;
        } else if (key == "DATA") {
            threads_env = caliper_env::kDuckdbDataThreads;
            memory_env  = caliper_env::kDuckdbDataMemoryLimit;
        } else if (key == "ARTIFACTS") {
            threads_env = caliper_env::kDuckdbArtifactsThreads;
            memory_env  = caliper_env::kDuckdbArtifactsMemoryLimit;
        }
    }
    return duckdb_limits_for(store ? store : "", threads_env, memory_env,
                             std::move(defaults));
}

// Resolve and apply limits via callbacks so duckdb_sizing.h stays DuckDB-free
// while each store passes its bound per-store environment constants directly.
template <typename SetThreadsFn, typename SetMemoryFn>
inline void duckdb_apply_resolved_limits(const char* store,
                                         const char* threads_env,
                                         const char* memory_env,
                                         const DuckDBSizing& sizing,
                                         SetThreadsFn&& set_threads,
                                         SetMemoryFn&& set_memory) {
    const DuckDBLimits defaults =
        duckdb_default_limits(sizing, machine_resources());
    const DuckDBLimits lim =
        duckdb_limits_for(store, threads_env, memory_env, defaults);
    set_threads(lim.threads);
    try {
        set_memory(lim.memory_limit);
    } catch (const std::exception& e) {
        std::fprintf(stderr,
                     "[duckdb] %s: ignoring memory_limit override \"%s\" (%s); "
                     "using %s\n",
                     store, lim.memory_limit.c_str(), e.what(),
                     defaults.memory_limit.c_str());
        set_memory(defaults.memory_limit);
    }
}

} // namespace caliper_host
